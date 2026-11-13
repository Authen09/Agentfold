"""Integration: the imported IR reconciles with real runtime behavior.

These tests import a graph and *independently* trace it across inputs that cover
every branch, then check the IR's statically/traced-declared targets against what
the graph actually does at runtime. This is the end-to-end guarantee behind the
importer: what we claim about routing is what happens when the graph runs.
"""

from __future__ import annotations

import pytest

from agentfold.importers.langgraph import import_graph
from agentfold.trace import trace_runs

pytest.importorskip("langgraph.graph")

from examples.graphs import (  # noqa: E402
    branching,
    dynamic_router,
    reflection_loop,
)

# Inputs chosen to exercise every branch of each graph.
_BRANCHING_INPUTS = [
    {"text": "please refund my charge"},  # -> billing
    {"text": "there is a bug / error"},  # -> tech
    {"text": "hello, a general question"},  # -> general
]


def _declared_targets(wf, src: str) -> set[str]:
    return {t for e in wf.edges if e.src == src and e.router for t in e.targets}


def test_static_targets_match_runtime_for_branching() -> None:
    wf = import_graph(branching.graph)  # targets are static (path map)
    observed = set(trace_runs(branching.graph, _BRANCHING_INPUTS).successors("triage"))
    declared = _declared_targets(wf, "triage")
    # Full-coverage inputs: runtime hits exactly the statically declared targets.
    assert observed == declared == {"tech", "billing", "general"}


def test_traced_targets_match_independent_runtime_for_dynamic_router() -> None:
    wf = import_graph(dynamic_router.graph, trace_inputs=dynamic_router.TRACE_INPUTS)
    observed = set(
        trace_runs(dynamic_router.graph, dynamic_router.TRACE_INPUTS).successors("classify")
    )
    assert _declared_targets(wf, "classify") == observed == {"path_a", "path_b"}
    # And the IR carries coverage so the "traced" claim is auditable.
    cov = wf.meta["router_coverage"]["classify"]
    assert cov["runs_ok"] == len(dynamic_router.TRACE_INPUTS)
    assert set(cov["target_counts"]) == {"path_a", "path_b"}


def test_cycle_runtime_stays_within_declared_targets() -> None:
    wf = import_graph(reflection_loop.graph, trace_inputs=reflection_loop.TRACE_INPUTS)
    res = trace_runs(reflection_loop.graph, reflection_loop.TRACE_INPUTS)
    observed = set(res.successors("critique"))
    # Runtime never routes somewhere the IR did not declare.
    assert observed <= _declared_targets(wf, "critique")
    assert "revise" in observed  # the loop body really runs
    # critique is a finish point, and the loop does terminate (reaches END).
    assert "critique" in wf.finish
    assert res.paths[0][-1] == "critique"


def test_no_runtime_successor_is_ever_undeclared() -> None:
    # The core invariant across all example graphs with conditional edges:
    # every successor seen at runtime was declared by the importer.
    for mod, inputs in [
        (branching, _BRANCHING_INPUTS),
        (dynamic_router, dynamic_router.TRACE_INPUTS),
        (reflection_loop, reflection_loop.TRACE_INPUTS),
    ]:
        wf = import_graph(mod.graph, trace_inputs=inputs)
        res = trace_runs(mod.graph, inputs)
        for cond in wf.conditional_edges:
            declared = set(cond.targets) | set(wf.finish)
            assert set(res.successors(cond.src)) <= declared
