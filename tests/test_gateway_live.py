"""G1 LIVE smoke test — real Anthropic calls through the gateway.

Skipped unless ``pytest --live`` AND ANTHROPIC_API_KEY is available (loaded from
.env). Makes a handful of small calls; the BudgetedClient's AGENTFOLD_MAX_USD is
the hard spend backstop. This is the end-to-end acceptance: a real OpenAI-style
HTTP request through the ASGI app reaches Anthropic and returns a valid response.
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("anthropic")

from agentfold.gateway._env import load_dotenv  # noqa: E402

load_dotenv()

pytestmark = pytest.mark.live
_NO_KEY = not os.environ.get("ANTHROPIC_API_KEY")
_skip_no_key = pytest.mark.skipif(_NO_KEY, reason="ANTHROPIC_API_KEY not set")


def _tc():
    from fastapi.testclient import TestClient

    from agentfold.gateway.app import create_app
    from agentfold.gateway.config import GatewayConfig
    from agentfold.llm.anthropic import AnthropicProvider
    from agentfold.llm.client import BudgetedClient

    cfg = GatewayConfig.from_dict(
        {
            "routes": {
                "agentfold-auto": {
                    "cheap": "claude-haiku-5-5",
                    "full": "claude-sonnet-5-5",
                    "verifier": "heuristic",  # no extra verify call -> cheaper smoke
                }
            },
            "keys": {
                "sk-active": {"mode": "active", "route": "agentfold-auto"},
                "sk-shadow": {"mode": "shadow", "route": "agentfold-auto"},
            },
        }
    )
    client = BudgetedClient(AnthropicProvider())  # AGENTFOLD_MAX_USD backstop
    return TestClient(create_app(cfg, client))


@_skip_no_key
def test_live_active_chat_completion() -> None:
    r = _tc().post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer sk-active"},
        json={
            "model": "agentfold-auto",
            "messages": [{"role": "user", "content": "What is the capital of France? One word."}],
        },
    )
    assert r.status_code == 200
    content = r.json()["choices"][0]["message"]["content"]
    assert content and "paris" in content.lower()
    assert r.headers["x-agentfold-tier"] in {"cheap", "full"}
    assert float(r.headers["x-agentfold-cost-usd"]) > 0


@_skip_no_key
def test_live_shadow_reports_would_be_saving() -> None:
    r = _tc().post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer sk-shadow"},
        json={
            "model": "agentfold-auto",
            "messages": [{"role": "user", "content": "Name the largest planet. One word."}],
        },
    )
    assert r.status_code == 200
    assert r.headers["x-agentfold-mode"] == "shadow"
    assert r.headers["x-agentfold-tier"] == "full"  # shadow always returns full
    assert "x-agentfold-would-save-usd" in r.headers


@_skip_no_key
def test_live_tool_round_trip() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    r = _tc().post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer sk-active"},
        json={
            "model": "agentfold-auto",
            "messages": [
                {"role": "user", "content": "Use the get_weather tool for Paris."}
            ],
            "tools": tools,
        },
    )
    assert r.status_code == 200
    # Tool turns go straight to full (no routing).
    assert r.headers["x-agentfold-tier"] == "full"
    choice = r.json()["choices"][0]
    # The model usually calls the tool; if it does, the call is well-formed.
    if choice["finish_reason"] == "tool_calls":
        assert choice["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
