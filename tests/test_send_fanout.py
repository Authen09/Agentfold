"""LangGraph ``Send`` (map-reduce fan-out) must be refused loudly, never crash late.

Bug found in euroha-lab Phase 0 recon (2026-12-03): a router returning
``[Send(...)]`` imported cleanly, ``analyze`` said ``compilable`` with zero
findings, and the compiled run crashed with ``TypeError: cannot use 'list' as a
dict key``. Parallel fan-out is a v0.1 non-goal, so it must surface as
``UnsupportedGraph`` / a BLOCK finding like every other unsupported construct.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

import pytest

from agentfold.analyze import NOT_COMPILABLE, analyze_graph
from agentfold.compile import compile
from agentfold.importers.langgraph import import_graph
from agentfold.ir import Edge, UnsupportedGraph
from agentfold.llm.client import BudgetedClient
from agentfold.llm.fake import FakeLLM

pytest.importorskip("langgraph.graph")
from langgraph.graph import END, START, StateGraph  # noqa: E402
from langgraph.types import Send  # noqa: E402

_M = {"model": "claude-haiku-5-5"}


class _S(TypedDict, total=False):
    items: list[int]
    out: Annotated[list[Any], operator.add]


def _send_graph(router: Any) -> Any:
    g = StateGraph(_S)
    g.add_node("plan", lambda s: {}, metadata=_M)
    g.add_node("work", lambda s: {"out": [s]}, metadata=_M)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", router, ["work"])
    g.add_edge("work", END)
    return g.compile()


def _comprehension_router(s: _S) -> list[Any]:
    # Send referenced only inside a comprehension (a nested code object on 3.11).
    return [Send("work", {"items": [i]}) for i in s.get("items", [])]


def _direct_router(s: _S) -> Any:
    return Send("work", {"items": s.get("items", [])})


@pytest.mark.parametrize("router", [_comprehension_router, _direct_router])
def test_import_refuses_send_router(router: Any) -> None:
    with pytest.raises(UnsupportedGraph, match="Send"):
        import_graph(_send_graph(router))


def test_import_refuses_send_in_lambda() -> None:
    app = _send_graph(lambda s: [Send("work", {"items": [i]}) for i in s["items"]])
    with pytest.raises(UnsupportedGraph, match="Send"):
        import_graph(app)


def test_analyzer_blocks_send_router() -> None:
    report = analyze_graph(_send_graph(_comprehension_router))
    assert report.verdict == NOT_COMPILABLE
    assert "send_fanout" in {f.code for f in report.findings}


def test_runtime_refuses_router_returning_send(tmp_path) -> None:
    # A router that hides Send behind a helper defeats static detection; the
    # runtime must still fail with UnsupportedGraph, not a TypeError.
    def helper(s: Any) -> list[Any]:
        return [Send("work", {})]

    wf = import_graph(_send_graph(lambda s: "work"))
    wf.edges = [
        Edge(src="plan", dst=None, router=helper, targets=["work"]) if e.src == "plan" else e
        for e in wf.edges
    ]
    runner = compile(wf, BudgetedClient(FakeLLM(), log_path=tmp_path / "r.jsonl"))
    with pytest.raises(UnsupportedGraph, match="Send|list"):
        runner.run({"items": [1, 2]})


def test_plain_string_router_unaffected(tmp_path) -> None:
    wf = import_graph(_send_graph(lambda s: "work"))
    runner = compile(wf, BudgetedClient(FakeLLM(), log_path=tmp_path / "r.jsonl"))
    assert runner.run({"items": [1]}).path == ["plan", "work"]
