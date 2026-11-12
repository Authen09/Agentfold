"""Tests for output capture (run.py --save-outputs) and the rejudge pass."""

from __future__ import annotations

import json

from agentfold.bench.rejudge import (
    format_report,
    judge_outputs,
    no_loss_pct,
)
from agentfold.bench.rejudge import (
    main as rejudge_main,
)
from agentfold.bench.run import main as run_main
from agentfold.llm.client import BudgetedClient
from agentfold.llm.fake import FakeLLM

MODEL = "claude-haiku-5-5"


def test_no_loss_pct() -> None:
    assert no_loss_pct(dict(compiled_better=3, equal=1, compiled_worse=0, uncertain=0)) == 100.0
    assert no_loss_pct(dict(compiled_better=1, equal=0, compiled_worse=1, uncertain=0)) == 50.0
    assert no_loss_pct(dict(compiled_better=0, equal=0, compiled_worse=0, uncertain=0)) == 0.0


def test_save_outputs_captures_records(tmp_path) -> None:
    outs = tmp_path / "outs.json"
    run_main(
        [
            "--provider", "fake", "--model", MODEL,
            "--workflow", "reflection", "--examples", "3", "--trials", "2",
            "--save-outputs", str(outs),
            "--checkpoint", str(tmp_path / "cp.json"),
            "--out", str(tmp_path / "r.md"),
        ]
    )
    records = json.loads(outs.read_text())
    assert len(records) == 6  # 3 examples x 2 trials
    for r in records:
        assert set(r) == {"workflow", "task", "baseline_out", "compiled_out"}
        assert r["workflow"] == "reflection"
        assert r["baseline_out"] and r["compiled_out"]


def test_judge_outputs_tallies(tmp_path) -> None:
    records = [
        {"workflow": "wf", "task": "t", "baseline_out": "a", "compiled_out": "b"}
        for _ in range(5)
    ]
    client = BudgetedClient(FakeLLM(), max_usd=1000.0, log_path=tmp_path / "r.jsonl")
    by_wf = judge_outputs(records, client, MODEL, seed=0)
    assert set(by_wf) == {"wf"}
    assert sum(by_wf["wf"].values()) == 5


def test_rejudge_main_multi_model(tmp_path) -> None:
    # First produce an outputs file.
    outs = tmp_path / "outs.json"
    run_main(
        [
            "--provider", "fake", "--model", MODEL,
            "--workflow", "reflection", "--examples", "2", "--trials", "1",
            "--save-outputs", str(outs),
            "--checkpoint", str(tmp_path / "cp.json"),
            "--out", str(tmp_path / "r.md"),
        ]
    )
    report_out = tmp_path / "rejudge.md"
    rc = rejudge_main(
        [
            "--provider", "fake",
            "--outputs", str(outs),
            "--judge-model", "claude-haiku-5-5",
            "--judge-model", "claude-sonnet-5-5",
            "--out", str(report_out),
        ]
    )
    assert rc == 0
    report = report_out.read_text()
    assert "claude-haiku-5-5" in report
    assert "claude-sonnet-5-5" in report
    assert "side by side" in report  # the cross-judge comparison table


def test_rejudge_missing_file_errors(tmp_path) -> None:
    rc = rejudge_main(["--provider", "fake", "--outputs", str(tmp_path / "nope.json")])
    assert rc == 2


def test_format_report_single_model_no_sidebyside() -> None:
    results = {"m": {"wf": {"compiled_better": 1, "equal": 0, "compiled_worse": 1, "uncertain": 0}}}
    report = format_report(results, provider="fake", spent_usd=0.0)
    assert "Judge: `m`" in report
    assert "side by side" not in report  # only one model -> no comparison table
