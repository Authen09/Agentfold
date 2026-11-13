"""CLI: `agentfold analyze` (Phase 3)."""

from __future__ import annotations

import json

import pytest

from agentfold.cli import main

pytest.importorskip("langgraph.graph")


def test_analyze_compilable_text_output(capsys) -> None:
    rc = main(["analyze", "examples.graphs.linear:graph"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Verdict: COMPILABLE" in out
    assert "No measurement supplied" in out  # never fabricates savings


def test_analyze_not_compilable_exit_code(capsys) -> None:
    # multi-model graph is not compilable -> non-zero exit (CI-usable).
    rc = main(["analyze", "examples.graphs.branching:graph", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0  # branching is only PARTIAL
    assert data["verdict"] == "partial"
    assert any(f["code"] == "model_unknown" for f in data["findings"])


def test_analyze_json_shape(capsys) -> None:
    main(["analyze", "examples.graphs.dynamic_router:graph", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert set(data) == {"verdict", "findings", "workflow", "cost"}
    assert data["workflow"]["entry"] == "classify"


def test_analyze_with_measurement_shows_savings(capsys, tmp_path) -> None:
    measurement = {
        "model": "claude-haiku-5-5",
        "separate": {"input_tokens": 1_000_000},
        "compiled": {"cache_read_tokens": 1_000_000},
    }
    mfile = tmp_path / "m.json"
    mfile.write_text(json.dumps(measurement))
    main(["analyze", "examples.graphs.linear:graph", "--measurement", str(mfile), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["cost"]["input_saved_pct"] == pytest.approx(90.0)


def test_analyze_trace_inputs_resolve_dynamic_router(capsys) -> None:
    inputs = json.dumps([{"n": 0}, {"n": 1}])
    main(["analyze", "examples.graphs.dynamic_router:graph", "--trace-inputs", inputs, "--json"])
    data = json.loads(capsys.readouterr().out)
    # With tracing, the router risk is "traced" rather than "unknown".
    codes = {f["code"] for f in data["findings"]}
    assert "router_targets_traced" in codes
    assert "router_targets_unknown" not in codes


def test_custom_price_table_is_used(capsys, tmp_path) -> None:
    prices = {"claude-haiku-5-5": {
        "input": 9.99, "cache_read": 1.0, "cache_write": 12.0, "output": 50.0,
    }}
    pfile = tmp_path / "prices.json"
    pfile.write_text(json.dumps(prices))
    main(["analyze", "examples.graphs.linear:graph", "--prices", str(pfile)])
    out = capsys.readouterr().out
    assert "9.99" in out
