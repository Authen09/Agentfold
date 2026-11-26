"""G1 launcher (offline): default config, JSON config load, app build with a fake client."""

from __future__ import annotations

import json

import pytest

from agentfold.gateway.__main__ import build_app, build_default_config, load_config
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
