"""Analyzer: verdicts + Proposition-1 reasons (Phase 3 acceptance tests).

PROJECT.md Phase 3: "a fixture graph for each blocker produces the right verdict
and reason." Each test below builds the minimal graph that triggers one blocker
or risk and asserts the verdict and the finding's code + Proposition tag.
"""

from __future__ import annotations

from typing import TypedDict

import pytest

from agentfold.analyze import (
    BLOCK,
    COMPILABLE,
    NOT_COMPILABLE,
    PARTIAL,
    RISK,
    Finding,
    analyze_graph,
    estimate_cost,
    verdict_for,
)
from agentfold.ir import ToolSpec
from agentfold.llm.pricing import ModelPrice
from agentfold.llm.types import Usage

pytest.importorskip("langgraph.graph")
from langgraph.graph import END, START, StateGraph  # noqa: E402

from examples.graphs import dynamic_router, linear  # noqa: E402


class _S(TypedDict, total=False):
    x: int


def _n(s: _S) -> _S:
    return s


def _tool() -> None:  # pragma: no cover - never called
    return None


def _codes(report) -> set[str]:
    return {f.code for f in report.findings}


def _finding(report, code) -> Finding:
    return next(f for f in report.findings if f.code == code)


# --- blockers -> not_compilable ---------------------------------------------


def test_multi_model_blocks() -> None:
    g = StateGraph(_S)
    g.add_node("a", _n, metadata={"model": "claude-haiku-5-5"})
    g.add_node("b", _n, metadata={"model": "claude-sonnet-5-5"})
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("b", END)
    report = analyze_graph(g.compile())
    assert report.verdict == NOT_COMPILABLE
    f = _finding(report, "multi_model")
    assert f.severity == BLOCK and f.proposition == "same_model"


def test_fan_out_blocks() -> None:
    g = StateGraph(_S)
    for name in ("a", "b", "c"):
        g.add_node(name, _n)
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("a", "c")
    g.add_edge("b", END)
    g.add_edge("c", END)
    report = analyze_graph(g.compile())
    assert report.verdict == NOT_COMPILABLE
    assert _finding(report, "fan_out").proposition == "structure"
    assert report.workflow is None  # import was refused


def test_human_in_loop_blocks() -> None:
    g = StateGraph(_S)
    g.add_node("a", _n, metadata={"model": "m"})
    g.add_node("b", _n, metadata={"model": "m"})
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("b", END)
    report = analyze_graph(g.compile(interrupt_before=["b"]))
    assert report.verdict == NOT_COMPILABLE
    assert "human_in_loop" in _codes(report)


def test_nondeterministic_tool_blocks() -> None:
    g = StateGraph(_S)
    g.add_node(
        "a", _n,
        metadata={"model": "m", "tools": [ToolSpec("rand", _tool, deterministic=False)]},
    )
    g.add_edge(START, "a")
    g.add_edge("a", END)
    report = analyze_graph(g.compile())
    assert report.verdict == NOT_COMPILABLE
    assert _finding(report, "nondeterministic_tool").proposition == "i_tools"


# --- risks -> partial -------------------------------------------------------


def test_unknown_tool_and_temperature_are_risks() -> None:
    g = StateGraph(_S)
    g.add_node(
        "a", _n,
        metadata={"model": "m", "tools": [ToolSpec("t", _tool)], "temperature": 0.7},
    )
    g.add_edge(START, "a")
    g.add_edge("a", END)
    report = analyze_graph(g.compile())
    assert report.verdict == PARTIAL
    assert {"tool_determinism_unknown", "nonzero_temperature"} <= _codes(report)
    assert _finding(report, "nonzero_temperature").proposition == "iii_decoding"


def test_unknown_model_is_a_risk() -> None:
    # branching-style graph with no model metadata -> cannot verify single model.
    report = analyze_graph("examples.graphs.branching:graph")
    assert report.verdict == PARTIAL
    assert "model_unknown" in _codes(report)


def test_router_unknown_vs_traced_targets() -> None:
    no_trace = analyze_graph(dynamic_router.graph)
    assert no_trace.verdict == PARTIAL
    assert "router_targets_unknown" in _codes(no_trace)

    traced = analyze_graph(dynamic_router.graph, trace_inputs=dynamic_router.TRACE_INPUTS)
    assert traced.verdict == PARTIAL
    assert "router_targets_traced" in _codes(traced)
    assert _finding(traced, "router_targets_traced").proposition == "ii_routing"


# --- the clean case ---------------------------------------------------------


def test_fully_specified_graph_is_compilable() -> None:
    g = StateGraph(_S)
    g.add_node(
        "a", _n,
        metadata={
            "model": "m", "temperature": 0.0,
            "tools": [ToolSpec("t", _tool, deterministic=True)],
        },
    )
    g.add_node("b", _n, metadata={"model": "m", "temperature": 0.0})
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("b", END)
    report = analyze_graph(g.compile())
    assert report.verdict == COMPILABLE
    assert report.findings == []


def test_linear_example_is_compilable() -> None:
    # The archetype agentfold helps: single model, linear, static.
    report = analyze_graph(linear.graph)
    assert report.verdict == COMPILABLE


# --- verdict aggregation ----------------------------------------------------


def test_verdict_for_precedence() -> None:
    block = Finding("x", BLOCK, "structure", "m")
    risk = Finding("y", RISK, "same_model", "m")
    assert verdict_for([]) == COMPILABLE
    assert verdict_for([risk]) == PARTIAL
    assert verdict_for([risk, block]) == NOT_COMPILABLE


# --- cost estimate (from measured usage, configurable prices) ----------------


def test_estimate_cost_prices_measured_usage_and_saving() -> None:
    prices = {"m": ModelPrice(input=1.0, cache_read=0.1, cache_write=1.25, output=5.0)}
    # separate: 1,000,000 full-price input tokens = $1.00 + output $0.00
    separate = Usage(input_tokens=1_000_000)
    # compiled: same tokens served from cache = $0.10
    compiled = Usage(cache_read_tokens=1_000_000)
    est = estimate_cost("m", separate, compiled, prices)
    assert est.separate_usd == pytest.approx(1.00)
    assert est.compiled_usd == pytest.approx(0.10)
    assert est.saved_usd == pytest.approx(0.90)
    assert est.input_saved_pct == pytest.approx(90.0)


def test_estimate_cost_handles_no_saving() -> None:
    prices = {"m": ModelPrice(input=1.0, cache_read=0.1, cache_write=1.25, output=5.0)}
    same = Usage(input_tokens=100)
    est = estimate_cost("m", same, same, prices)
    assert est.saved_usd == pytest.approx(0.0)
    assert est.saved_pct == pytest.approx(0.0)


# --- completeness: report EVERY reason, not just the first --------------------


def test_reports_all_blockers_not_just_the_first() -> None:
    # Multi-model AND fan-out: the old analyzer hid multi_model behind the import
    # refusal; now both are reported so the user sees everything to fix.
    g = StateGraph(_S)
    g.add_node("a", _n, metadata={"model": "claude-haiku-5-5"})
    g.add_node("b", _n, metadata={"model": "claude-sonnet-5-5"})
    g.add_node("c", _n, metadata={"model": "claude-opus-5-5"})
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("a", "c")  # fan-out
    g.add_edge("b", END)
    g.add_edge("c", END)
    report = analyze_graph(g.compile())
    assert report.verdict == NOT_COMPILABLE
    assert {"fan_out", "multi_model"} <= _codes(report)
    assert report.workflow is None  # structurally un-importable


def test_model_blocker_surfaced_even_when_structurally_blocked() -> None:
    # A structural blocker must not hide the multi-model problem.
    g = StateGraph(_S)
    g.add_node("a", _n, metadata={"model": "claude-haiku-5-5"})
    g.add_node("b", _n, metadata={"model": "claude-sonnet-5-5"})
    g.add_edge(START, "a")
    g.add_edge(["a"], "b")  # waiting edge -> fan-in blocker
    g.add_edge(["b"], "a")
    report = analyze_graph(g.compile())
    assert {"fan_in", "multi_model"} <= _codes(report)


def test_fallback_nodes_lists_implicated_nodes() -> None:
    report = analyze_graph("examples.graphs.branching:graph")
    # every node has an unknown model -> all are fallback candidates
    assert set(report.fallback_nodes) == {"triage", "tech", "billing", "general"}


# --- dynamic human-in-the-loop (best-effort) --------------------------------


def test_dynamic_interrupt_is_detected_as_risk() -> None:
    from langgraph.types import interrupt

    def hitl(state: _S) -> _S:
        interrupt("need a human")
        return state

    g = StateGraph(_S)
    g.add_node("a", _n, metadata={"model": "m"})
    g.add_node("hitl", hitl, metadata={"model": "m"})
    g.add_edge(START, "a")
    g.add_edge("a", "hitl")
    g.add_edge("hitl", END)
    report = analyze_graph(g.compile())
    assert report.verdict == PARTIAL
    f = _finding(report, "dynamic_interrupt")
    assert f.severity == RISK and f.nodes == ["hitl"]


# --- detector and importer never drift --------------------------------------


@pytest.mark.parametrize(
    "build",
    [
        pytest.param("fanout", id="fanout"),
        pytest.param("fanin", id="fanin"),
        pytest.param("subgraph", id="subgraph"),
    ],
)
def test_structural_detector_agrees_with_importer(build: str) -> None:
    from agentfold.importers.langgraph import import_graph, structural_issues
    from agentfold.ir import UnsupportedGraph

    g = StateGraph(_S)
    if build == "fanout":
        for name in ("a", "b", "c"):
            g.add_node(name, _n)
        g.add_edge(START, "a")
        g.add_edge("a", "b")
        g.add_edge("a", "c")
        g.add_edge("b", END)
        g.add_edge("c", END)
    elif build == "fanin":
        for name in ("a", "b", "c"):
            g.add_node(name, _n)
        g.add_edge(START, "a")
        g.add_edge(["a"], "c")
        g.add_edge(["b", "c"], "a")
    else:  # subgraph
        inner = StateGraph(_S)
        inner.add_node("x", _n)
        inner.add_edge(START, "x")
        inner.add_edge("x", END)
        g.add_node("sub", inner.compile())
        g.add_edge(START, "sub")
        g.add_edge("sub", END)

    app = g.compile()
    # If the detector flags it, the importer must refuse it, and vice versa.
    assert structural_issues(app.builder)  # non-empty
    with pytest.raises(UnsupportedGraph):
        import_graph(app)
