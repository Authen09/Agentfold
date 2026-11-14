"""Example: a two-model workflow (drafter on Haiku, critic on Sonnet).

Different base models in one workflow violate Proposition 1's same-model rule, so
the single-conversation collapse is not faithful.

Expected analysis: NOT COMPILABLE (multi_model).
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict, total=False):
    topic: str
    draft: str
    critique: str


def drafter(state: State) -> State:
    return {"draft": f"draft about {state['topic']}"}


def critic(state: State) -> State:
    return {"critique": "some critique"}


def build():
    g = StateGraph(State)
    g.add_node("drafter", drafter, metadata={"model": "claude-haiku-5-5"})
    g.add_node("critic", critic, metadata={"model": "claude-sonnet-5-5"})
    g.add_edge(START, "drafter")
    g.add_edge("drafter", "critic")
    g.add_edge("critic", END)
    return g.compile()


INPUTS = [{"topic": "otters"}]

graph = build()
