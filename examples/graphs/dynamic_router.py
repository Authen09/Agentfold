"""Example 3: a router registered WITHOUT a path map (dynamic targets).

``classify`` routes by returning a node name directly, and the conditional edge
is added with no path map. LangGraph therefore records no possible targets, so
static inspection cannot know them: the importer must either flag the edge
``"unknown"`` (no inputs given) or discover the targets by *tracing real runs*.

Expected IR: 3 nodes; entry ``classify``; finish ``[path_a, path_b]``; one
conditional edge at ``classify`` whose targets are empty+``"unknown"`` without
trace inputs, and ``{path_a, path_b}`` + ``"traced"`` once traced.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict, total=False):
    n: int
    result: str


def classify(state: State) -> State:
    return state


def route(state: State) -> str:
    # Returns a node name directly; no path map is registered for this edge.
    return "path_a" if state["n"] % 2 == 0 else "path_b"


def path_a(state: State) -> State:
    return {"result": "even"}


def path_b(state: State) -> State:
    return {"result": "odd"}


def build():
    g = StateGraph(State)
    g.add_node("classify", classify)
    g.add_node("path_a", path_a)
    g.add_node("path_b", path_b)
    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", route)  # no path map -> dynamic targets
    g.add_edge("path_a", END)
    g.add_edge("path_b", END)
    return g.compile()


# Inputs that exercise BOTH branches, for tracing.
TRACE_INPUTS = [{"n": 0}, {"n": 1}, {"n": 2}, {"n": 3}]

graph = build()
