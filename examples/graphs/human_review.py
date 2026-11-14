"""Example: a human-in-the-loop graph (draft -> [human review] -> publish).

The graph is compiled with ``interrupt_before=["publish"]`` so a person approves
before publishing. A paused, human-gated step cannot be folded into an autonomous
single conversation — a v0.1 non-goal.

Expected analysis: NOT COMPILABLE (human_in_loop).
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

_MODEL = "claude-haiku-5-5"


class State(TypedDict, total=False):
    topic: str
    draft: str
    published: str


def draft(state: State) -> State:
    return {"draft": f"draft about {state['topic']}"}


def publish(state: State) -> State:
    return {"published": state.get("draft", "")}


def build():
    g = StateGraph(State)
    g.add_node("draft", draft, metadata={"model": _MODEL})
    g.add_node("publish", publish, metadata={"model": _MODEL})
    g.add_edge(START, "draft")
    g.add_edge("draft", "publish")
    g.add_edge("publish", END)
    # pause for a human to approve before 'publish' runs
    return g.compile(interrupt_before=["publish"])


INPUTS = [{"topic": "otters"}]

graph = build()
