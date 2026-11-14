"""The worked examples analyze to their documented verdicts, and the driver runs."""

from __future__ import annotations

import pytest

from agentfold.analyze import analyze_graph

pytest.importorskip("langgraph.graph")

# (module, expected verdict, a code that must appear in the findings or None)
EXPECTED = [
    ("linear", "compilable", None),
    ("rag_answer", "compilable", None),
    ("plan_execute", "compilable", None),
    ("branching", "partial", "model_unknown"),
    ("dynamic_router", "partial", "router_targets_unknown"),
    ("reflection_loop", "partial", "model_unknown"),
    ("multi_model", "not_compilable", "multi_model"),
    ("tool_search", "not_compilable", "nondeterministic_tool"),
    ("fan_out", "not_compilable", "fan_out"),
    ("human_review", "not_compilable", "human_in_loop"),
]


@pytest.mark.parametrize("name,verdict,code", EXPECTED, ids=[e[0] for e in EXPECTED])
def test_example_verdict(name: str, verdict: str, code: str | None) -> None:
    report = analyze_graph(f"examples.graphs.{name}:graph")
    assert report.verdict == verdict
    if code is not None:
        assert code in {f.code for f in report.findings}


def test_run_examples_driver_runs_clean(capsys) -> None:
    from examples.run_examples import EXAMPLE_MODULES, main

    rc = main()
    out = capsys.readouterr().out
    assert rc == 0
    for name in EXAMPLE_MODULES:
        assert name in out
    # compilable examples report a saving; blockers are not benched.
    assert "compilable" in out and "not_compilable" in out


def test_run_example_reports_savings_for_compilable() -> None:
    from examples.run_examples import run_example

    row = run_example("plan_execute")
    assert row["verdict"] == "compilable"
    assert row["savings"] is not None and row["savings"] > 0
