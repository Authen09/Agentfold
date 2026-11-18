"""Router Phase 6: `agentfold route` CLI smoke on a FakeLLM workflow (offline).

Acceptance (ROUTER_PROJECT.md Phase 6): the CLI smoke on a FakeLLM workflow produces a
report with BOTH savings (compile-saving and route-saving).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentfold.cli import main

pytest.importorskip("langgraph")  # the route command compile-benches a real LangGraph graph


def _dataset(tmp_path: Path) -> str:
    rows = [
        {"id": "q1", "question": "What is 2+2?", "answer": "4", "kind": "numeric",
         "source": "t", "choices": []},
        {"id": "q2", "question": "capital of France?", "answer": "paris", "kind": "text",
         "source": "t", "choices": []},
    ]
    p = tmp_path / "ds.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return str(p)


def test_route_cli_reports_both_savings(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main([
        "route", "examples.graphs.linear:graph",
        "--dataset", _dataset(tmp_path),
        "--provider", "fake", "--metric", "none",
    ])
    out = capsys.readouterr().out
    assert code == 0
    assert "Compile-saving" in out
    assert "Route-saving" in out
    assert "Route quality gate" in out


def test_route_cli_json_has_both_savings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main([
        "route", "examples.graphs.linear:graph",
        "--dataset", _dataset(tmp_path), "--provider", "fake", "--json",
    ])
    out = capsys.readouterr().out
    assert code == 0
    rep = json.loads(out)
    assert "compile_saved_pct" in rep and "route_saved_pct" in rep
    assert set(rep["route"]) == {"always_cheap", "naive_heuristic", "cascade",
                                 "always_full", "oracle"}
