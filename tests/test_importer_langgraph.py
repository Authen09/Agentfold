"""LangGraph -> IR importer (Phase 2 acceptance tests).

Covers the three acceptance tests from PROJECT.md section 6, Phase 2:
  1. Each example graph imports to the expected nodes, edges, entry, finish.
  2. Conditional-edge targets are static where possible, traced otherwise, and
     flagged (never guessed) when neither is available.
  3. Unsupported constructs raise UnsupportedGraph with a clear message.
"""

from __future__ import annotations

from typing import Literal, TypedDict

import pytest

from agentfold.importers.langgraph import import_graph, load_graph
from agentfold.ir import UnsupportedGraph

langgraph = pytest.importorskip("langgraph.graph")
from langgraph.graph import END, START, StateGraph  # noqa: E402
from langgraph.types import Command  # noqa: E402

from examples.graphs import (  # noqa: E402
    branching,
    dynamic_router,
    linear,
    reflection_loop,
)

# --- Acceptance test 1: structure of the three example graphs ---------------


def test_linear_structure() -> None:
    wf = import_graph(linear.graph)
    assert set(wf.nodes) == {"outline", "draft", "review"}
    assert wf.entry == "outline"
    assert wf.finish == ["review"]
    assert {(e.src, e.dst) for e in wf.static_edges} == {
        ("outline", "draft"),
        ("draft", "review"),
    }
    assert wf.conditional_edges == []
    # best-effort AgentNode fields come from node metadata, not guesses.
    assert wf.nodes["outline"].model == "claude-haiku-5-5"
    assert wf.nodes["outline"].system_prompt == "Outline it."
    # live runnables are stashed in meta, keeping the IR contract fields intact.
    assert set(wf.meta["node_runnables"]) == set(wf.nodes)


def test_branching_structure() -> None:
    wf = import_graph(branching.graph)
    assert set(wf.nodes) == {"triage", "tech", "billing", "general"}
    assert wf.entry == "triage"
    assert wf.finish == ["billing", "general", "tech"]
    assert len(wf.conditional_edges) == 1
    assert wf.static_edges == []


def test_dynamic_router_structure() -> None:
    wf = import_graph(dynamic_router.graph, trace_inputs=dynamic_router.TRACE_INPUTS)
    assert set(wf.nodes) == {"classify", "path_a", "path_b"}
    assert wf.entry == "classify"
    assert wf.finish == ["path_a", "path_b"]
    assert len(wf.conditional_edges) == 1


def test_reflection_loop_is_imported_with_its_cycle() -> None:
    # The archetypal agent pattern: a cycle (revise -> critique -> revise ...)
    # where the router node is also a finish point.
    wf = import_graph(reflection_loop.graph, trace_inputs=reflection_loop.TRACE_INPUTS)
    assert set(wf.nodes) == {"draft", "critique", "revise"}
    assert wf.entry == "draft"
    assert wf.finish == ["critique"]  # critique can route to END
    assert {(e.src, e.dst) for e in wf.static_edges} == {
        ("draft", "critique"),
        ("revise", "critique"),  # the back-edge is preserved
    }
    (cond,) = wf.conditional_edges
    assert cond.src == "critique"
    assert cond.targets == ["revise"]  # END is a finish, not a target
    assert wf.router_provenance("critique") == "static"


# --- Acceptance test 2: conditional-edge targets (static / traced / unknown) -


def test_static_targets_from_path_map() -> None:
    wf = import_graph(branching.graph)
    (cond,) = wf.conditional_edges
    assert cond.src == "triage"
    assert cond.dst is None
    assert sorted(cond.targets) == ["billing", "general", "tech"]
    assert wf.router_provenance("triage") == "static"
    assert callable(cond.router)


def test_dynamic_targets_unknown_without_tracing() -> None:
    wf = import_graph(dynamic_router.graph)  # no trace inputs
    (cond,) = wf.conditional_edges
    assert cond.targets == []  # not guessed
    assert wf.router_provenance("classify") == "unknown"


def test_dynamic_targets_discovered_by_tracing() -> None:
    wf = import_graph(dynamic_router.graph, trace_inputs=dynamic_router.TRACE_INPUTS)
    (cond,) = wf.conditional_edges
    assert sorted(cond.targets) == ["path_a", "path_b"]
    assert wf.router_provenance("classify") == "traced"


# --- Acceptance test 3: unsupported constructs raise, never silently skip ----


class _S(TypedDict, total=False):
    x: int


def _n(s: _S) -> _S:
    return s


def test_unconditional_fanout_raises() -> None:
    g = StateGraph(_S)
    for name in ("a", "b", "c"):
        g.add_node(name, _n)
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("a", "c")
    g.add_edge("b", END)
    g.add_edge("c", END)
    with pytest.raises(UnsupportedGraph, match="fans out unconditionally"):
        import_graph(g.compile())


def test_fanin_waiting_edges_raise() -> None:
    g = StateGraph(_S)
    for name in ("a", "b", "c"):
        g.add_node(name, _n)
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge(["a"], "c")
    g.add_edge(["b", "c"], "a")
    with pytest.raises(UnsupportedGraph, match="fan-in"):
        import_graph(g.compile())


def test_conditional_entry_point_raises() -> None:
    g = StateGraph(_S)
    g.add_node("a", _n)
    g.add_node("b", _n)
    g.set_conditional_entry_point(lambda s: "a", {"go": "a"})
    g.add_edge("a", END)
    with pytest.raises(UnsupportedGraph, match="conditional entry point"):
        import_graph(g.compile())


def test_subgraph_node_raises() -> None:
    inner = StateGraph(_S)
    inner.add_node("x", _n)
    inner.add_edge(START, "x")
    inner.add_edge("x", END)
    sub = inner.compile()

    outer = StateGraph(_S)
    outer.add_node("sub", sub)  # a compiled graph used as a node
    outer.add_edge(START, "sub")
    outer.add_edge("sub", END)
    with pytest.raises(UnsupportedGraph, match="subgraph"):
        import_graph(outer.compile())


def test_typed_command_goto_node_raises() -> None:
    def router_node(s: _S) -> Command[Literal["a", "b"]]:
        return Command(goto="a" if s.get("x", 0) > 0 else "b")

    g = StateGraph(_S)
    g.add_node("router_node", router_node)
    g.add_node("a", _n)
    g.add_node("b", _n)
    g.add_edge(START, "router_node")
    g.add_edge("a", END)
    g.add_edge("b", END)
    with pytest.raises(UnsupportedGraph, match="Command"):
        import_graph(g.compile())


# --- terminal nodes: implicit END, never silently dropped --------------------


def test_node_without_outgoing_edge_becomes_implicit_finish() -> None:
    # 'dead' has no outgoing edge; LangGraph terminates it at END. The importer
    # must record it as a finish node, not drop it.
    g = StateGraph(_S)
    g.add_node("start", _n)
    g.add_node("dead", _n)
    g.add_edge(START, "start")
    g.add_edge("start", "dead")
    wf = import_graph(g.compile())
    assert "dead" in wf.finish
    assert wf.meta["implicit_finish"] == ["dead"]
    # every node is either routed onward or a finish point — nothing stranded
    routed = {e.src for e in wf.edges}
    for nid in wf.nodes:
        assert nid in routed or nid in wf.finish


# --- best-effort model extraction (metadata > closure > unknown) -------------


class _FakeModel:
    """Stands in for a chat model: exposes a ``.model`` id like real SDKs do."""

    def __init__(self, model: str) -> None:
        self.model = model


def _make_agent(model_id: str):
    llm = _FakeModel(model_id)  # bound in the node's closure, not in metadata

    def node(state: _S) -> _S:
        _ = llm.model
        return state

    return node


def test_model_extracted_from_node_closure() -> None:
    g = StateGraph(_S)
    g.add_node("answer", _make_agent("claude-sonnet-5-5"))  # no metadata
    g.add_edge(START, "answer")
    g.add_edge("answer", END)
    wf = import_graph(g.compile())
    assert wf.nodes["answer"].model == "claude-sonnet-5-5"
    assert wf.meta["model_provenance"]["answer"] == "closure"


def test_metadata_model_wins_over_closure() -> None:
    g = StateGraph(_S)
    g.add_node(
        "answer",
        _make_agent("claude-sonnet-5-5"),
        metadata={"model": "claude-haiku-5-5"},
    )
    g.add_edge(START, "answer")
    g.add_edge("answer", END)
    wf = import_graph(g.compile())
    assert wf.nodes["answer"].model == "claude-haiku-5-5"
    assert wf.meta["model_provenance"]["answer"] == "metadata"


def test_model_unknown_when_absent_and_never_guessed() -> None:
    g = StateGraph(_S)
    g.add_node("plain", _n)  # no model anywhere
    g.add_edge(START, "plain")
    g.add_edge("plain", END)
    wf = import_graph(g.compile())
    assert wf.nodes["plain"].model == ""
    assert wf.meta["model_provenance"]["plain"] == "unknown"


# --- load_graph helper -------------------------------------------------------


def test_load_graph_by_module_attr() -> None:
    g = load_graph("examples.graphs.linear:graph")
    wf = import_graph(g)
    assert wf.entry == "outline"
