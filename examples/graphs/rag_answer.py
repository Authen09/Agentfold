"""Example: a retrieval-augmented answer pipeline (retrieve -> answer).

A realistic single-model, linear pattern: one node gathers context, the next
answers from it. No routing, one shared model — the archetype agentfold compiles
cleanly. (Pure Python; the "retrieval" is a stub so the example runs offline.)

Expected analysis: COMPILABLE.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

_MODEL = "claude-haiku-5-5"


class State(TypedDict, total=False):
    question: str
    context: str
    answer: str


def retrieve(state: State) -> State:
    return {"context": f"notes relevant to: {state['question']}"}


def answer(state: State) -> State:
    return {"answer": f"answer to {state['question']} using {state['context']}"}


def build():
    g = StateGraph(State)
    g.add_node("retrieve", retrieve, metadata={"model": _MODEL, "system_prompt": "Gather."})
    g.add_node("answer", answer, metadata={"model": _MODEL, "system_prompt": "Answer."})
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "answer")
    g.add_edge("answer", END)
    return g.compile()


INPUTS = [
    {"question": "what is prompt caching?"},
    {"question": "when does compiling help?"},
    {"question": "how do agents share context?"},
]

graph = build()
