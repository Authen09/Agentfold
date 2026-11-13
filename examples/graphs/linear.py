"""Example 1: a linear writing pipeline (outline -> draft -> review).

The archetype agentfold *helps*: three phases of one train of thought. Nodes are
pure Python (no LLM) so importing and tracing are free and deterministic. Each
node carries ``metadata`` with the model / system prompt it would use, so the
importer's best-effort AgentNode extraction has something real to read.

Expected IR: 3 nodes; entry ``outline``; finish ``[review]``; two static edges
``outline->draft`` and ``draft->review``; no conditional edges.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

_MODEL = "claude-haiku-5-5"


class State(TypedDict, total=False):
    topic: str
    outline: str
    draft: str
    review: str


def outline(state: State) -> State:
    return {"outline": f"outline for: {state['topic']}"}


def draft(state: State) -> State:
    return {"draft": f"draft based on {state['outline']}"}


def review(state: State) -> State:
    return {"review": f"review of: {state['draft']}"}


def build():
    g = StateGraph(State)
    g.add_node("outline", outline, metadata={"model": _MODEL, "system_prompt": "Outline it."})
    g.add_node("draft", draft, metadata={"model": _MODEL, "system_prompt": "Write the draft."})
    g.add_node("review", review, metadata={"model": _MODEL, "system_prompt": "Review the draft."})
    g.add_edge(START, "outline")
    g.add_edge("outline", "draft")
    g.add_edge("draft", "review")
    g.add_edge("review", END)
    return g.compile()


graph = build()
