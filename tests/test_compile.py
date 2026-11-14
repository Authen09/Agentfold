"""Compiler + runtime (Phase 4 acceptance tests), all offline via FakeLLM.

PROJECT.md Phase 4 tests:
  - same route taken as the original on scripted inputs;
  - the message list is append-only (prefix stable across steps);
  - a fallback node executes separately and its result is merged;
  - the budget limit stops a run with BudgetExceeded.
"""

from __future__ import annotations

from typing import Any, TypedDict

import pytest

from agentfold.compile import compile, compile_from_analysis
from agentfold.importers.langgraph import import_graph
from agentfold.llm.client import BudgetedClient
from agentfold.llm.fake import FakeLLM
from agentfold.llm.types import BudgetExceeded

pytest.importorskip("langgraph.graph")
from langgraph.graph import END, START, StateGraph  # noqa: E402

from examples.graphs import dynamic_router, linear  # noqa: E402

_HAIKU = "claude-haiku-5-5"


def _client(tmp_path, provider=None, **kw) -> BudgetedClient:
    return BudgetedClient(
        provider or FakeLLM(), log_path=tmp_path / "runs.jsonl", **kw
    )


class _RecordingProvider:
    """Wraps FakeLLM and records (cache, message-count) per call."""

    def __init__(self) -> None:
        self._fake = FakeLLM()
        self.calls: list[dict[str, Any]] = []

    def complete(self, *, model, system, messages, cache=False):
        self.calls.append({"cache": cache, "n_messages": len(messages), "model": model})
        return self._fake.complete(model=model, system=system, messages=messages, cache=cache)


class _S(TypedDict, total=False):
    n: int
    topic: str
    out: str


def _n(s: _S) -> _S:
    return s


# --- 1. same route as the original ------------------------------------------


def _orig_path(graph, payload) -> list[str]:
    return [next(iter(chunk)) for chunk in graph.stream(payload, stream_mode="updates")]


def test_route_matches_original_direct_router(tmp_path) -> None:
    # dynamic_router routes on the input ("n"), so the simulator reproduces it.
    runner = compile(import_graph(dynamic_router.graph), _client(tmp_path), default_model=_HAIKU)
    for n in (0, 1, 2, 3):
        compiled = [next(iter(u)) for u in runner.stream({"n": n})]
        assert compiled == _orig_path(dynamic_router.graph, {"n": n})


def test_route_matches_original_path_map(tmp_path) -> None:
    def route(s: _S) -> str:
        return "even" if s["n"] % 2 == 0 else "odd"

    g = StateGraph(_S)
    g.add_node("classify", _n)
    g.add_node("path_a", _n)
    g.add_node("path_b", _n)
    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", route, {"even": "path_a", "odd": "path_b"})
    g.add_edge("path_a", END)
    g.add_edge("path_b", END)
    app = g.compile()
    runner = compile(import_graph(app), _client(tmp_path), default_model=_HAIKU)
    for n in (0, 1):
        compiled = [next(iter(u)) for u in runner.stream({"n": n})]
        assert compiled == _orig_path(app, {"n": n})


# --- 2. append-only transcript ----------------------------------------------


def test_transcript_is_append_only(tmp_path) -> None:
    runner = compile(import_graph(linear.graph), _client(tmp_path))
    result = runner.run({"topic": "otters"})
    assert result.path == ["outline", "draft", "review"]
    snaps = [s.messages for s in result.steps]
    # each step's transcript starts with the previous step's transcript verbatim
    for earlier, later in zip(snaps, snaps[1:], strict=False):
        assert later[: len(earlier)] == earlier
        assert len(later) > len(earlier)  # it only grew
    assert len(snaps[-1]) == 6  # 3 compiled steps x (role + assistant)


# --- 3. fallback executes separately and is merged --------------------------


def test_fallback_node_runs_separately_and_merges(tmp_path) -> None:
    g = StateGraph(_S)
    g.add_node("a", _n, metadata={"model": _HAIKU})
    g.add_node("b", _n, metadata={"model": _HAIKU})
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("b", END)
    rec = _RecordingProvider()
    runner = compile(import_graph(g.compile()), _client(tmp_path, rec), fallback_nodes=["b"])
    result = runner.run({"topic": "x"})

    modes = {s.node: s.mode for s in result.steps}
    assert modes == {"a": "compiled", "b": "fallback"}
    # compiled call is cached; the fallback is a separate, UN-cached call that
    # still sees the context so far (so it re-sends the prefix at full price).
    assert rec.calls[0]["cache"] is True
    assert rec.calls[1]["cache"] is False
    assert rec.calls[1]["n_messages"] == 3  # context (2) + its own role
    # the fallback result is merged into state and the shared transcript.
    assert "b" in result.state
    # the merged transcript stays valid user/assistant-alternating (real APIs
    # reject consecutive same-role messages).
    roles = [m["role"] for m in result.steps[-1].messages]
    assert all(roles[i] != roles[i + 1] for i in range(len(roles) - 1))


# --- 4. budget stops the run ------------------------------------------------


def test_budget_limit_stops_run(tmp_path) -> None:
    client = _client(tmp_path, FakeLLM(output_tokens=1_000_000), max_usd=0.60)
    runner = compile(import_graph(linear.graph), client)
    with pytest.raises(BudgetExceeded):
        runner.run({"topic": "x"})
    assert client.n_calls >= 1


# --- interface + guards -----------------------------------------------------


def test_input_is_shown_in_the_transcript(tmp_path) -> None:
    # The task input must reach the conversation (the model needs to see it), and
    # distinct inputs must produce distinct transcripts (so a bench's per-example
    # cache stays cold instead of reusing an identical prior prefix).
    runner = compile(import_graph(linear.graph), _client(tmp_path))
    a = runner.run({"topic": "otters"})
    b = runner.run({"topic": "quantum computing"})
    first = a.steps[0].messages[0]["content"]
    assert "otters" in first and "[task]" in first
    assert a.steps[-1].messages != b.steps[-1].messages  # input changes the transcript


def test_invoke_returns_final_state(tmp_path) -> None:
    runner = compile(import_graph(linear.graph), _client(tmp_path))
    state = runner.invoke({"topic": "otters"})
    assert {"outline", "draft", "review"} <= set(state)
    assert state["topic"] == "otters"  # input preserved


def test_compile_rejects_unknown_fallback_node(tmp_path) -> None:
    with pytest.raises(ValueError, match="unknown node"):
        compile(import_graph(linear.graph), _client(tmp_path), fallback_nodes=["ghost"])


def test_missing_model_raises_at_compile(tmp_path) -> None:
    # dynamic_router nodes have no model; without a default, compile refuses early.
    with pytest.raises(ValueError, match="no model"):
        compile(import_graph(dynamic_router.graph), _client(tmp_path))


def test_compile_rejects_multiple_models(tmp_path) -> None:
    g = StateGraph(_S)
    g.add_node("a", _n, metadata={"model": "claude-haiku-5-5"})
    g.add_node("b", _n, metadata={"model": "claude-sonnet-5-5"})
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("b", END)
    with pytest.raises(ValueError, match="multiple models"):
        compile(import_graph(g.compile()), _client(tmp_path))


def test_compile_allows_divergent_model_when_marked_fallback(tmp_path) -> None:
    # The same-model rule applies only to COMPILED nodes; a divergent model is
    # fine if that node runs as a fallback (its own call).
    g = StateGraph(_S)
    g.add_node("a", _n, metadata={"model": "claude-haiku-5-5"})
    g.add_node("b", _n, metadata={"model": "claude-sonnet-5-5"})
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("b", END)
    runner = compile(import_graph(g.compile()), _client(tmp_path), fallback_nodes=["b"])
    result = runner.run({"topic": "x"})
    assert {s.node: s.mode for s in result.steps} == {"a": "compiled", "b": "fallback"}


def test_compaction_is_applied_and_bounds_the_transcript(tmp_path) -> None:
    calls = {"n": 0}

    def keep_last_two(messages):
        calls["n"] += 1
        return messages[-2:]

    runner = compile(
        import_graph(linear.graph), _client(tmp_path), compaction=keep_last_two
    )
    result = runner.run({"topic": "x"})
    assert calls["n"] == 3  # invoked once per step
    assert all(len(s.messages) <= 2 for s in result.steps)  # transcript stays bounded


def test_max_steps_guards_nonterminating_loop(tmp_path) -> None:
    def loop(s: _S) -> str:
        return "a"  # always routes back to itself -> infinite in the simulator

    g = StateGraph(_S)
    g.add_node("a", _n, metadata={"model": _HAIKU})
    g.add_node("b", _n, metadata={"model": _HAIKU})
    g.add_edge(START, "a")
    g.add_conditional_edges("a", loop, {"a": "a", "b": "b"})
    g.add_edge("b", END)
    runner = compile(import_graph(g.compile()), _client(tmp_path), max_steps=5)
    with pytest.raises(RuntimeError, match="max_steps"):
        runner.run({"n": 0})


def test_compile_from_analysis_uses_fallback_nodes(tmp_path) -> None:
    from agentfold.analyze import analyze_graph

    report = analyze_graph("examples.graphs.branching:graph")
    # branching routes on node-produced state, so every node is a fallback here;
    # we only assert the wiring: the runner inherits the report's fallback set.
    runner = compile_from_analysis(report, _client(tmp_path), default_model=_HAIKU)
    assert runner.fallback_nodes == set(report.fallback_nodes)


def test_compile_from_analysis_refuses_not_importable(tmp_path) -> None:
    from agentfold.analyze import analyze_graph

    g = StateGraph(_S)
    for name in ("a", "b", "c"):
        g.add_node(name, _n)
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("a", "c")  # fan-out -> not importable
    g.add_edge("b", END)
    g.add_edge("c", END)
    report = analyze_graph(g.compile())
    with pytest.raises(ValueError, match="not importable"):
        compile_from_analysis(report, _client(tmp_path))
