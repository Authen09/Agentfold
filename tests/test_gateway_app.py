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


def test_streaming_requested_is_rejected_in_g0(tmp_path) -> None:
    body = _body()
    body["stream"] = True
    r = _client(tmp_path).post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {ACTIVE_KEY}"},
        json=body,
    )
    assert r.status_code == 400  # streaming is G1
