"""Example: a node using a non-deterministic tool (a live web search).

A tool whose output varies for the same input breaks Proposition 1(i): the single
conversation could not be replayed faithfully. The tool determinism is declared
via node metadata (``ToolSpec(deterministic=False)``).

Expected analysis: NOT COMPILABLE (nondeterministic_tool).
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agentfold.ir import ToolSpec

_MODEL = "claude-haiku-5-5"


class State(TypedDict, total=False):
    query: str
    hits: str
    answer: str


def web_search(query: str) -> str:  # pragma: no cover - illustrative stub
    return "live results (vary over time)"


def search(state: State) -> State:
    return {"hits": web_search(state["query"])}


def answer(state: State) -> State:
    return {"answer": f"answer using {state['hits']}"}


def build():
    g = StateGraph(State)
    g.add_node(
        "search",
        search,
        metadata={
            "model": _MODEL,
            "tools": [ToolSpec(name="web_search", fn=web_search, deterministic=False)],
        },
    )
    g.add_node("answer", answer, metadata={"model": _MODEL})
    g.add_edge(START, "search")
    g.add_edge("search", "answer")
    g.add_edge("answer", END)
    return g.compile()


INPUTS = [{"query": "latest agentfold release"}]

graph = build()
