"""Example 2: a support triage router with a STATIC path map.

``triage`` classifies a ticket and routes to one of three handlers. The router is
registered with an explicit path map, so the possible targets are knowable by
static inspection alone — no tracing required.

Expected IR: 4 nodes; entry ``triage``; finish ``[billing, general, tech]``; one
conditional edge at ``triage`` with targets ``{tech, billing, general}`` and
provenance ``"static"``.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict, total=False):
    text: str
    kind: str
    answer: str


def triage(state: State) -> State:
    text = state["text"].lower()
    if "refund" in text or "charge" in text:
        kind = "billing"
    elif "error" in text or "bug" in text:
        kind = "tech"
    else:
        kind = "general"
    return {"kind": kind}


def route(state: State) -> str:
    return {"billing": "pay", "tech": "fix", "general": "misc"}[state["kind"]]


def tech(state: State) -> State:
    return {"answer": "escalated to engineering"}


def billing(state: State) -> State:
    return {"answer": "refund processed"}


def general(state: State) -> State:
    return {"answer": "here is some general help"}


def build():
    g = StateGraph(State)
    g.add_node("triage", triage)
    g.add_node("tech", tech)
    g.add_node("billing", billing)
    g.add_node("general", general)
    g.add_edge(START, "triage")
    # Explicit path map -> targets are statically known.
    g.add_conditional_edges(
        "triage",
        route,
        {"fix": "tech", "pay": "billing", "misc": "general"},
    )
    g.add_edge("tech", END)
    g.add_edge("billing", END)
    g.add_edge("general", END)
    return g.compile()


graph = build()
