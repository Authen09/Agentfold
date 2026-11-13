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


def test_trace_coverage_counts_and_run_totals() -> None:
    res = trace_runs(dynamic_router.graph, dynamic_router.TRACE_INPUTS)
    assert res.n_inputs == len(dynamic_router.TRACE_INPUTS)
    assert res.n_ok == len(dynamic_router.TRACE_INPUTS)
    # TRACE_INPUTS = n in {0,1,2,3} -> even x2 (path_a), odd x2 (path_b)
    assert res.coverage("classify") == {"path_a": 2, "path_b": 2}


def test_trace_coverage_reflects_partial_sampling() -> None:
    # Only even inputs -> path_b is never seen; coverage makes that visible.
    res = trace_runs(dynamic_router.graph, [{"n": 0}, {"n": 2}])
    assert res.coverage("classify") == {"path_a": 2}
    assert res.successors("classify") == ["path_a"]  # path_b absent, not guessed


def test_n_ok_excludes_errored_inputs() -> None:
    res = trace_runs(dynamic_router.graph, [{"n": 0}, {}, {"n": 1}])
    assert res.n_inputs == 3
    assert res.n_ok == 2  # the empty input errored
