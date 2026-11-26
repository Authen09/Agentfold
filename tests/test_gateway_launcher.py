"""G1 launcher (offline): default config, JSON config load, app build with a fake client."""

from __future__ import annotations

import json

import pytest

from agentfold.gateway.__main__ import build_app, build_default_config, load_config
from agentfold.gateway.config import GatewayConfig
from agentfold.llm.client import BudgetedClient
from agentfold.llm.fake import FakeLLM


def test_default_config_has_route_and_key() -> None:
    cfg = build_default_config(mode="active", dev_key="sk-x")
    assert "agentfold-auto" in cfg.routes
    assert cfg.routes["agentfold-auto"].cheap_model == "claude-haiku-5-5"
    assert cfg.keys["sk-x"].mode == "active"


def test_load_config_from_json(tmp_path) -> None:
    p = tmp_path / "gw.json"
    p.write_text(
        json.dumps(
            {
                "routes": {"r": {"cheap": "claude-haiku-5-5", "full": "claude-sonnet-5-5"}},
                "keys": {"k": {"route": "r"}},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(p)
    assert "r" in cfg.routes and "k" in cfg.keys


def test_build_app_with_injected_client_serves(tmp_path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    client = BudgetedClient(FakeLLM(), log_path=tmp_path / "g.jsonl", max_usd=100.0)
    app = build_app(build_default_config(mode="active", dev_key="sk-x"), client)
    tc = TestClient(app)
    r = tc.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer sk-x"},
        json={"model": "agentfold-auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"]


def test_build_app_rejects_model_without_price() -> None:
    # A cross-provider route whose GPT model has no price must fail loudly, not
    # be silently mispriced (provider prices are operator-supplied, not fabricated).
    cfg = GatewayConfig.from_dict(
        {
            "routes": {"mix": {"cheap": "anthropic/claude-haiku-5-5", "full": "openai/gpt-x"}},
            "keys": {"k": {"route": "mix"}},
        }
    )
    with pytest.raises(ValueError, match="no price for model"):
        build_app(cfg)  # no injected client -> tries to build providers + validate prices


def test_cross_provider_route_dispatches_per_tier(tmp_path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from agentfold.llm.multi import MultiProvider
    from agentfold.llm.pricing import PRICES

    cfg = GatewayConfig.from_dict(
        {
            "routes": {
                "mix": {
                    "cheap": "anthropic/claude-haiku-5-5",
                    "full": "openai/gpt-x",
                    "verifier": "heuristic",
                }
            },
            "keys": {"sk": {"mode": "active", "route": "mix"}},
            "prices": {"gpt-x": {"input": 1.0, "output": 2.0}},
        }
    )
    anth, oai = FakeLLM(), FakeLLM()
    multi = MultiProvider(
        {"anthropic": anth, "openai": oai}, cfg.model_providers(), default="anthropic"
    )
    client = BudgetedClient(multi, log_path=tmp_path / "g.jsonl", max_usd=100.0,
                            prices={**PRICES, **cfg.prices})
    tc = TestClient(build_app(cfg, client))

    # A plain request routes to the CHEAP tier -> anthropic provider.
    r1 = tc.post(
        "/v1/chat/completions", headers={"Authorization": "Bearer sk"},
        json={"model": "mix", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r1.status_code == 200 and r1.headers["x-agentfold-tier"] == "cheap"
    assert (anth.calls, oai.calls) == (1, 0)

    # A tool request passes through to the FULL tier -> openai provider.
    r2 = tc.post(
        "/v1/chat/completions", headers={"Authorization": "Bearer sk"},
        json={
            "model": "mix",
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": [{"type": "function", "function": {"name": "w", "parameters": {}}}],
        },
    )
    assert r2.status_code == 200 and r2.headers["x-agentfold-tier"] == "full"
    assert oai.calls == 1  # the full tier dispatched to the OpenAI provider
