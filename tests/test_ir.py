"""IR structural helpers and validation (Phase 2)."""

from __future__ import annotations

import pytest

from agentfold.ir import AgentNode, Edge, UnsupportedGraph, Workflow


def _node(nid: str) -> AgentNode:
    return AgentNode(id=nid, model="m", system_prompt="s")


def test_edge_partitions_and_provenance() -> None:
    wf = Workflow(
        nodes={"a": _node("a"), "b": _node("b"), "c": _node("c")},
        edges=[
            Edge(src="a", dst=None, router=lambda s: "b", targets=["b", "c"]),
            Edge(src="b", dst="c"),
        ],
        entry="a",
        finish=["c"],
        meta={"router_provenance": {"a": "static"}},
    )
    assert [e.src for e in wf.static_edges] == ["b"]
    assert [e.src for e in wf.conditional_edges] == ["a"]
    assert {e.src for e in wf.edges_from("a")} == {"a"}
    assert wf.router_provenance("a") == "static"
    assert wf.router_provenance("missing") == "unknown"  # never guessed
    wf.validate()  # should not raise


def test_validate_rejects_dangling_entry() -> None:
    wf = Workflow(nodes={"a": _node("a")}, edges=[], entry="ghost", finish=[])
    with pytest.raises(UnsupportedGraph, match="entry node 'ghost'"):
        wf.validate()


def test_validate_rejects_edge_to_undefined_node() -> None:
    wf = Workflow(
        nodes={"a": _node("a")},
        edges=[Edge(src="a", dst="b")],
        entry="a",
        finish=[],
    )
    with pytest.raises(UnsupportedGraph, match="undefined node"):
        wf.validate()


def test_validate_rejects_router_target_to_undefined_node() -> None:
    wf = Workflow(
        nodes={"a": _node("a")},
        edges=[Edge(src="a", dst=None, router=lambda s: "x", targets=["x"])],
        entry="a",
        finish=[],
    )
    with pytest.raises(UnsupportedGraph, match="target 'x'"):
        wf.validate()
