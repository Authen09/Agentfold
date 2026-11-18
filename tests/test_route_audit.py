"""Router Phase 7: `agentfold analyze --route-dataset` reports routing headroom too.

The free audit becomes "what you'd save from compiling AND from routing" on one command.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentfold.cli import main

pytest.importorskip("langgraph")


def _dataset(tmp_path: Path) -> str:
    rows = [
        {"question": "What is 2+2?", "answer": "4", "kind": "numeric"},
        {"question": "capital of France?", "answer": "paris", "kind": "text"},
    ]
    p = tmp_path / "qa.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return str(p)


def test_analyze_without_route_dataset_is_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["analyze", "examples.graphs.linear:graph"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Verdict:" in out
    assert "Routing headroom" not in out  # only shown when a dataset is supplied


def test_analyze_with_route_dataset_adds_routing_headroom(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["analyze", "examples.graphs.linear:graph",
                 "--route-dataset", _dataset(tmp_path), "--provider", "fake"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Verdict:" in out  # still the compile audit
    assert "Routing headroom" in out  # plus the routing audit
    assert "%" in out


def test_analyze_route_dataset_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["analyze", "examples.graphs.linear:graph",
                 "--route-dataset", _dataset(tmp_path), "--provider", "fake", "--json"])
    rep = json.loads(capsys.readouterr().out)
    assert code == 0
    assert "routing" in rep
    assert "headroom" in rep["routing"] and "needs_full" in rep["routing"]
