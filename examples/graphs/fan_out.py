"""Example: a parallel fan-out (dispatch -> worker_a AND worker_b).

Two unconditional edges out of one node run the workers concurrently. The IR
represents one source per edge and does not model parallelism, so the importer
refuses it (a v0.1 non-goal).

Expected analysis: NOT COMPILABLE (fan_out, structural).
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

_MODEL = "claude-haiku-5-5"


class State(TypedDict, total=False):
    task: str
    a: str
    b: str


def dispatch(state: State) -> State:
    return state


def worker_a(state: State) -> State:
    return {"a": "a done"}


def worker_b(state: State) -> State:
    return {"b": "b done"}


def build():
    g = StateGraph(State)
    g.add_node("dispatch", dispatch, metadata={"model": _MODEL})
    g.add_node("worker_a", worker_a, metadata={"model": _MODEL})
    g.add_node("worker_b", worker_b, metadata={"model": _MODEL})
    g.add_edge(START, "dispatch")
    g.add_edge("dispatch", "worker_a")  # fan-out: two unconditional edges
    g.add_edge("dispatch", "worker_b")
    g.add_edge("worker_a", END)
    g.add_edge("worker_b", END)
    return g.compile()


INPUTS = [{"task": "crunch"}]

graph = build()
