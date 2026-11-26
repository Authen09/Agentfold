"""G0 app: the FastAPI OpenAI-compatible endpoint, driven over HTTP via TestClient.

TestClient speaks HTTP to the ASGI app exactly as an openai-SDK / LangChain
``base_url=`` client would, so this is the G0 acceptance test: a real HTTP call
returns a valid OpenAI response and the tier decision shows in the headers.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from agentfold.gateway.app import create_app  # noqa: E402
from agentfold.gateway.config import GatewayConfig  # noqa: E402
from agentfold.llm.client import BudgetedClient  # noqa: E402
from agentfold.llm.fake import FakeLLM  # noqa: E402

ACTIVE_KEY = "sk-active"
SHADOW_KEY = "sk-shadow"


def _config() -> GatewayConfig:
    return GatewayConfig.from_dict(
        {
            "routes": {
                "agentfold-auto": {
                    "cheap": "claude-haiku-5-5",
                    "full": "claude-sonnet-5-5",
                    "verifier": "heuristic",
                }
            },
            "keys": {
                ACTIVE_KEY: {"mode": "active", "route": "agentfold-auto"},
                SHADOW_KEY: {"mode": "shadow", "route": "agentfold-auto"},
            },
        }
    )


def _client(tmp_path) -> TestClient:
    budgeted = BudgetedClient(FakeLLM(), log_path=tmp_path / "g.jsonl", max_usd=100.0)
    app = create_app(_config(), budgeted)
    return TestClient(app)


def _body() -> dict:
    return {
        "model": "agentfold-auto",
        "messages": [{"role": "user", "content": "what is 2+2?"}],
    }


def test_healthz(tmp_path) -> None:
    r = _client(tmp_path).get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_models_lists_route_aliases(tmp_path) -> None:
    r = _client(tmp_path).get("/v1/models")
    assert r.status_code == 200
    ids = [m["id"] for m in r.json()["data"]]
    assert "agentfold-auto" in ids


def test_chat_completion_returns_valid_openai_response(tmp_path) -> None:
    r = _client(tmp_path).post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {ACTIVE_KEY}"},
        json=_body(),
    )
    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "chat.completion"
    assert data["model"] == "agentfold-auto"
    msg = data["choices"][0]["message"]
    assert msg["role"] == "assistant"
    assert msg["content"]  # non-empty
    assert data["usage"]["total_tokens"] > 0
    # The tier decision is visible in the response headers.
    assert r.headers["x-agentfold-tier"] in {"cheap", "full"}
    assert r.headers["x-agentfold-mode"] == "active"
    assert r.headers["x-agentfold-escalated"] in {"true", "false"}
    # A normal FakeLLM answer is trusted by the heuristic verifier -> cheap.
    assert r.headers["x-agentfold-tier"] == "cheap"


def test_shadow_key_returns_full_and_reports_would_be_saving(tmp_path) -> None:
    r = _client(tmp_path).post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {SHADOW_KEY}"},
        json=_body(),
    )
    assert r.status_code == 200
    # Shadow mode returns the FULL answer (quality never at risk) ...
    assert r.headers["x-agentfold-mode"] == "shadow"
    assert r.headers["x-agentfold-tier"] == "full"
    # ... while reporting what routing WOULD have done and saved.
    assert r.headers["x-agentfold-would-tier"] == "cheap"
    assert float(r.headers["x-agentfold-would-save-usd"]) > 0


def test_unknown_key_is_401(tmp_path) -> None:
    r = _client(tmp_path).post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer nope"},
        json=_body(),
    )
    assert r.status_code == 401


def test_missing_auth_is_401(tmp_path) -> None:
    r = _client(tmp_path).post("/v1/chat/completions", json=_body())
    assert r.status_code == 401


def test_events_log_written_with_routing_outcome(tmp_path) -> None:
    import json

    events = tmp_path / "events.jsonl"
    budgeted = BudgetedClient(FakeLLM(), log_path=tmp_path / "g.jsonl", max_usd=100.0)
    app = create_app(_config(), budgeted, events_log=events)
    tc = TestClient(app)
    tc.post("/v1/chat/completions", headers={"Authorization": f"Bearer {ACTIVE_KEY}"}, json=_body())
    tc.post("/v1/chat/completions", headers={"Authorization": f"Bearer {SHADOW_KEY}"}, json=_body())

    rows = [json.loads(line) for line in events.read_text().splitlines() if line.strip()]
    assert len(rows) == 2
    active, shadow = rows
    assert active["mode"] == "active" and active["tier"] == "cheap"
    assert active["key"].startswith("…")  # key redacted, not stored in full
    assert active["verifier"] == "heuristic"  # recorded so the dashboard can judge the saving
    assert "cost_usd" in active and "content" not in json.dumps(active)
    # shadow row carries the would-be saving + the measured quality (agreement).
    assert shadow["mode"] == "shadow"
    assert "would_be_saving_usd" in shadow
    assert "would_be_agree" in shadow  # heuristic agreement judged in shadow by default


def test_active_quality_floor_monitors_agreement(tmp_path) -> None:
    import json

    cfg = GatewayConfig.from_dict(
        {
            "routes": {
                "agentfold-auto": {
                    "cheap": "claude-haiku-5-5",
                    "full": "claude-sonnet-5-5",
                    "verifier": "heuristic",
                    "agreement": "heuristic",
                }
            },
            "keys": {
                "sk-floor": {
                    "mode": "active",
                    "route": "agentfold-auto",
                    "min_agreement": 0.9,
                    "monitor_sample": 1.0,  # monitor every request
                }
            },
        }
    )
    events = tmp_path / "e.jsonl"
    budgeted = BudgetedClient(FakeLLM(), log_path=tmp_path / "g.jsonl", max_usd=100.0)
    tc = TestClient(create_app(cfg, budgeted, events_log=events))
    for _ in range(3):
        r = tc.post(
            "/v1/chat/completions", headers={"Authorization": "Bearer sk-floor"}, json=_body()
        )
        assert r.status_code == 200
    rows = [json.loads(line) for line in events.read_text().splitlines() if line.strip()]
    # Every active request was sampled -> each carries a live agreement observation.
    assert len(rows) == 3
    assert all(r["mode"] == "active" for r in rows)
    assert all("monitored_agree" in r for r in rows)


def test_hashed_key_authenticates(tmp_path) -> None:
    import hashlib

    bearer = "sk-secret-123"
    hashed = "sha256:" + hashlib.sha256(bearer.encode()).hexdigest()
    cfg = GatewayConfig.from_dict(
        {
            "routes": {"agentfold-auto": {"cheap": "claude-haiku-5-5",
                                          "full": "claude-sonnet-5-5"}},
            "keys": {hashed: {"mode": "active", "route": "agentfold-auto"}},  # no plaintext at rest
        }
    )
    budgeted = BudgetedClient(FakeLLM(), log_path=tmp_path / "g.jsonl", max_usd=100.0)
    tc = TestClient(create_app(cfg, budgeted))
    r = tc.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {bearer}"},  # raw key; config holds only the hash
        json=_body(),
    )
    assert r.status_code == 200
    r2 = tc.post(
        "/v1/chat/completions", headers={"Authorization": "Bearer wrong"}, json=_body()
    )
    assert r2.status_code == 401


def test_rate_limit_returns_429(tmp_path) -> None:
    cfg = GatewayConfig.from_dict(
        {
            "routes": {"agentfold-auto": {"cheap": "claude-haiku-5-5",
                                          "full": "claude-sonnet-5-5"}},
            "keys": {"sk-rl": {"mode": "active", "route": "agentfold-auto", "rpm": 2}},
        }
    )
    budgeted = BudgetedClient(FakeLLM(), log_path=tmp_path / "g.jsonl", max_usd=100.0)
    tc = TestClient(create_app(cfg, budgeted))
    hdr = {"Authorization": "Bearer sk-rl"}
    codes = [tc.post("/v1/chat/completions", headers=hdr, json=_body()).status_code
             for _ in range(4)]
    # burst of 2 allowed, then 429s.
    assert codes[:2] == [200, 200]
    assert 429 in codes[2:]


def test_event_log_rotates_at_size_cap(tmp_path) -> None:
    events = tmp_path / "e.jsonl"
    budgeted = BudgetedClient(FakeLLM(), log_path=tmp_path / "g.jsonl", max_usd=100.0)
    # Tiny cap forces a rotation after the first row.
    tc = TestClient(create_app(_config(), budgeted, events_log=events, events_max_bytes=50))
    for _ in range(3):
        tc.post("/v1/chat/completions", headers={"Authorization": f"Bearer {ACTIVE_KEY}"},
                json=_body())
    # the rotated file exists, and the live file holds only the most recent row
    # (not the full history) -> the live log is bounded.
    assert (tmp_path / "e.jsonl.1").exists()
    live_lines = [line for line in events.read_text().splitlines() if line.strip()]
    assert len(live_lines) == 1


def test_errors_are_logged_as_events(tmp_path) -> None:
    import json

    events = tmp_path / "e.jsonl"
    budgeted = BudgetedClient(FakeLLM(), log_path=tmp_path / "g.jsonl", max_usd=100.0)
    tc = TestClient(create_app(_config(), budgeted, events_log=events))
    # unknown key -> 401, should be logged as an error event
    tc.post("/v1/chat/completions", headers={"Authorization": "Bearer nope"}, json=_body())
    # malformed -> 400
    tc.post(
        "/v1/chat/completions", headers={"Authorization": f"Bearer {ACTIVE_KEY}"},
        json={"model": "agentfold-auto", "messages": ["bad"]},
    )
    rows = [json.loads(line) for line in events.read_text().splitlines() if line.strip()]
    errors = [r for r in rows if r.get("mode") == "error"]
    assert len(errors) == 2
    assert {e["status"] for e in errors} == {401, 400}
    assert all("content" not in json.dumps(e) for e in errors)

    from agentfold.gateway.dashboard import summarize
    assert summarize(rows).n_errors == 2


def test_malformed_messages_is_400_not_500(tmp_path) -> None:
    r = _client(tmp_path).post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {ACTIVE_KEY}"},
        json={"model": "agentfold-auto", "messages": ["not an object"]},
    )
    assert r.status_code == 400


def test_provider_error_is_502_not_500(tmp_path) -> None:
    class _Boom:
        def complete(self, **_kwargs):
            raise RuntimeError("provider down")

    budgeted = BudgetedClient(_Boom(), log_path=tmp_path / "g.jsonl", max_usd=100.0)
    tc = TestClient(create_app(_config(), budgeted))
    r = tc.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {ACTIVE_KEY}"},
        json=_body(),
    )
    assert r.status_code == 502
    # The upstream exception text is not leaked to the caller.
    assert "provider down" not in r.text


def test_upstream_4xx_surfaces_as_4xx_not_502(tmp_path) -> None:
    class _BadRequest(Exception):
        status_code = 400

    class _Boom:
        def complete(self, **_kwargs):
            raise _BadRequest("unsupported tool_choice for this model")

    budgeted = BudgetedClient(_Boom(), log_path=tmp_path / "g.jsonl", max_usd=100.0)
    tc = TestClient(create_app(_config(), budgeted))
    r = tc.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {ACTIVE_KEY}"},
        json=_body(),
    )
    # A 4xx from upstream is the caller's bad request, surfaced as 4xx (not 502).
    assert r.status_code == 400
    assert "unsupported tool_choice" not in r.text  # upstream detail not leaked


def test_global_backstop_is_503_not_500(tmp_path) -> None:
    # A minuscule global cap trips BudgetExceeded on the first completed call.
    budgeted = BudgetedClient(FakeLLM(), log_path=tmp_path / "g.jsonl", max_usd=1e-6)
    tc = TestClient(create_app(_config(), budgeted))
    r = tc.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {ACTIVE_KEY}"},
        json=_body(),
    )
    assert r.status_code == 503


def test_per_key_cap_rejects_second_request(tmp_path) -> None:
    cfg = GatewayConfig.from_dict(
        {
            "routes": {
                "agentfold-auto": {
                    "cheap": "claude-haiku-5-5",
                    "full": "claude-sonnet-5-5",
                    "verifier": "heuristic",
                }
            },
            # Tiny cap + reject: the first request fits, the second is over.
            "keys": {
                "sk-capped": {
                    "mode": "active",
                    "route": "agentfold-auto",
                    "monthly_cap_usd": 1e-5,
                    "on_cap": "reject",
                }
            },
        }
    )
    budgeted = BudgetedClient(FakeLLM(), log_path=tmp_path / "g.jsonl", max_usd=100.0)
    tc = TestClient(create_app(cfg, budgeted))
    hdr = {"Authorization": "Bearer sk-capped"}
    r1 = tc.post("/v1/chat/completions", headers=hdr, json=_body())
    assert r1.status_code == 200  # first request fits (cap overshoot by one allowed)
    r2 = tc.post("/v1/chat/completions", headers=hdr, json=_body())
    assert r2.status_code == 402  # now over cap -> rejected


def _sse_payloads(text: str) -> list[dict]:
    """Parse ``data: {...}`` SSE lines into dicts, dropping the [DONE] sentinel."""
    import json

    out = []
    for line in text.splitlines():
        if line.startswith("data: "):
            body = line[len("data: "):]
            if body.strip() == "[DONE]":
                continue
            out.append(json.loads(body))
    return out


def test_streaming_returns_sse_and_reassembles(tmp_path) -> None:
    body = _body()
    body["stream"] = True
    r = _client(tmp_path).post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {ACTIVE_KEY}"},
        json=body,
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    # Decision headers are still present on the streamed response.
    assert r.headers["x-agentfold-tier"] == "cheap"
    assert r.text.strip().endswith("data: [DONE]")
    chunks = _sse_payloads(r.text)
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    # Reassembled content deltas equal the model's answer.
    content = "".join(
        c["choices"][0]["delta"].get("content", "")
        for c in chunks
    )
    assert content.startswith("[fake:")
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_tool_request_returns_tool_calls(tmp_path) -> None:
    body = _body()
    body["tools"] = [
        {"type": "function", "function": {"name": "get_weather", "parameters": {}}}
    ]
    r = _client(tmp_path).post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {ACTIVE_KEY}"},
        json=body,
    )
    assert r.status_code == 200
    # Tool turns go straight to full (no routing) and return tool_calls.
    assert r.headers["x-agentfold-tier"] == "full"
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"][0]["function"]["name"] == "get_weather"


def test_streamed_tool_request_emits_tool_call_delta(tmp_path) -> None:
    body = _body()
    body["stream"] = True
    body["tools"] = [
        {"type": "function", "function": {"name": "get_weather", "parameters": {}}}
    ]
    r = _client(tmp_path).post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {ACTIVE_KEY}"},
        json=body,
    )
    assert r.status_code == 200
    chunks = _sse_payloads(r.text)
    tool_deltas = [
        c["choices"][0]["delta"]["tool_calls"]
        for c in chunks
        if "tool_calls" in c["choices"][0]["delta"]
    ]
    assert tool_deltas and tool_deltas[0][0]["function"]["name"] == "get_weather"
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_streaming_include_usage_emits_usage_chunk(tmp_path) -> None:
    body = _body()
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    r = _client(tmp_path).post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {ACTIVE_KEY}"},
        json=body,
    )
    assert r.status_code == 200
    chunks = _sse_payloads(r.text)
    usage_chunks = [c for c in chunks if c.get("usage")]
    assert usage_chunks and usage_chunks[-1]["usage"]["total_tokens"] > 0
    assert usage_chunks[-1]["choices"] == []


def test_multi_turn_tool_conversation_does_not_crash(tmp_path) -> None:
    # A follow-up turn carrying a tool result must be accepted (not 500) and
    # routed to full. (Real tool-result -> answer fidelity is covered by the
    # Anthropic translation unit tests + the live test.)
    body = {
        "model": "agentfold-auto",
        "messages": [
            {"role": "user", "content": "weather in Paris?"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "c1", "type": "function",
                             "function": {"name": "get_weather", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "15C sunny"},
        ],
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
    }
    r = _client(tmp_path).post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {ACTIVE_KEY}"},
        json=body,
    )
    assert r.status_code == 200
    assert r.headers["x-agentfold-tier"] == "full"


def test_stream_passthrough_key_skips_routing(tmp_path) -> None:
    cfg = GatewayConfig.from_dict(
        {
            "routes": {
                "agentfold-auto": {
                    "cheap": "claude-haiku-5-5",
                    "full": "claude-sonnet-5-5",
                    "verifier": "heuristic",
                }
            },
            "keys": {
                "sk-sp": {
                    "mode": "active",
                    "route": "agentfold-auto",
                    "stream_passthrough": True,
                }
            },
        }
    )
    budgeted = BudgetedClient(FakeLLM(), log_path=tmp_path / "g.jsonl", max_usd=100.0)
    tc = TestClient(create_app(cfg, budgeted))
    body = _body()
    body["stream"] = True
    r = tc.post("/v1/chat/completions", headers={"Authorization": "Bearer sk-sp"}, json=body)
    assert r.status_code == 200
    # Streamed call with stream_passthrough -> straight to full, no cheap/verify.
    assert r.headers["x-agentfold-tier"] == "full"
    assert budgeted.n_calls == 1
