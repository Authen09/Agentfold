"""Runtime tracing of real LangGraph runs (Phase 2)."""

from __future__ import annotations

import pytest

from agentfold.trace import TraceResult, trace_runs

pytest.importorskip("langgraph.graph")

from examples.graphs import dynamic_router  # noqa: E402


def test_trace_records_paths_and_successors() -> None:
    res = trace_runs(dynamic_router.graph, [{"n": 0}, {"n": 1}])
    assert isinstance(res, TraceResult)
    # even -> path_a, odd -> path_b
    assert res.paths[0] == ["classify", "path_a"]
    assert res.paths[1] == ["classify", "path_b"]
    assert res.successors("classify") == ["path_a", "path_b"]
    assert res.errors == []


def test_trace_observed_targets_union_over_runs() -> None:
    res = trace_runs(dynamic_router.graph, dynamic_router.TRACE_INPUTS)
    assert res.observed_targets["classify"] == {"path_a", "path_b"}


def test_trace_records_errors_without_crashing_batch() -> None:
    # Missing key "n" raises inside the router; batch continues for good inputs.
    res = trace_runs(dynamic_router.graph, [{"n": 0}, {}, {"n": 1}])
    assert res.successors("classify") == ["path_a", "path_b"]
    assert len(res.errors) == 1
    assert res.errors[0][0] == 1  # the bad input's index


def test_trace_requires_streamable_app() -> None:
    with pytest.raises(TypeError, match="stream"):
        trace_runs(object(), [{"n": 0}])
