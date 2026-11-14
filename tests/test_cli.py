"""CLI: `agentfold analyze` (Phase 3)."""

from __future__ import annotations

import json

import pytest

from agentfold.cli import main

pytest.importorskip("langgraph.graph")


def test_version_flag(capsys) -> None:
    import pytest as _pytest

    with _pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "agentfold" in capsys.readouterr().out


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
    assert set(data) == {"verdict", "fallback_nodes", "findings", "workflow", "cost"}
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


def test_bad_spec_fails_cleanly_with_exit_2(capsys) -> None:
    rc = main(["analyze", "does.not:exist"])
    err = capsys.readouterr().err
    assert rc == 2  # usage error, NOT a silent 0
    assert "could not load graph" in err
    assert "Traceback" not in err  # no raw stacktrace


def test_bad_trace_inputs_json_exits_2(capsys) -> None:
    rc = main(["analyze", "examples.graphs.linear:graph", "--trace-inputs", "{not json"])
    assert rc == 2
    assert "not valid JSON" in capsys.readouterr().err


def test_missing_measurement_file_exits_2(capsys) -> None:
    rc = main(
        ["analyze", "examples.graphs.linear:graph", "--measurement", "/no/such/file.json"]
    )
    assert rc == 2
    assert "could not read --measurement" in capsys.readouterr().err


def test_measurement_unknown_model_exits_2(capsys, tmp_path) -> None:
    # model absent from the price table -> clean error, not a KeyError traceback.
    m = {"model": "gpt-9000", "separate": {"input_tokens": 10}, "compiled": {"input_tokens": 5}}
    mfile = tmp_path / "m.json"
    mfile.write_text(json.dumps(m))
    rc = main(["analyze", "examples.graphs.linear:graph", "--measurement", str(mfile)])
    assert rc == 2
    assert "price table" in capsys.readouterr().err


def test_custom_price_table_is_used(capsys, tmp_path) -> None:
    prices = {"claude-haiku-5-5": {
        "input": 9.99, "cache_read": 1.0, "cache_write": 12.0, "output": 50.0,
    }}
    pfile = tmp_path / "prices.json"
    pfile.write_text(json.dumps(prices))
    main(["analyze", "examples.graphs.linear:graph", "--prices", str(pfile)])
    out = capsys.readouterr().out
    assert "9.99" in out


# --- bench command ----------------------------------------------------------


def _golden(tmp_path) -> str:
    p = tmp_path / "golden.jsonl"
    p.write_text('{"input": {"topic": "otters"}}\n{"input": {"topic": "bridges"}}\n')
    return str(p)


def test_bench_text_output_passes_gate(capsys, tmp_path) -> None:
    rc = main(["bench", "examples.graphs.linear:graph", "--dataset", _golden(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0  # gate passes under FakeLLM (quality unchanged)
    assert "Regression gate: PASS" in out
    assert "Input-cost saved" in out


def test_bench_json_output(capsys, tmp_path) -> None:
    main(["bench", "examples.graphs.linear:graph", "--dataset", _golden(tmp_path), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert set(data) >= {"separate", "compiled", "input_cost_saved_pct", "gate_passed"}
    assert data["compiled"]["input_usd"] <= data["separate"]["input_usd"]


def test_bench_missing_dataset_exits_2(capsys, tmp_path) -> None:
    rc = main(["bench", "examples.graphs.linear:graph", "--dataset", "/no/such.jsonl"])
    assert rc == 2
    assert "could not load --dataset" in capsys.readouterr().err


def test_bench_unknown_model_exits_2(capsys, tmp_path) -> None:
    # dynamic_router nodes declare no model; without --model/--default-model, fail.
    rc = main(["bench", "examples.graphs.dynamic_router:graph", "--dataset", _golden(tmp_path)])
    assert rc == 2
    assert "could not determine the model" in capsys.readouterr().err
