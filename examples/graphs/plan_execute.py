"""Example: a plan-then-execute pipeline (plan -> step -> step -> synthesize).

A longer single-model chain of "phases of one train of thought" — the more steps
share a growing prefix, the more caching compiling can reclaim. Linear, one
model, no routing.

Expected analysis: COMPILABLE.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

_MODEL = "claude-haiku-5-5"


class State(TypedDict, total=False):
    goal: str
    plan: str
    step1: str
    step2: str
    result: str


def plan(state: State) -> State:
    return {"plan": f"plan for {state['goal']}"}


def step1(state: State) -> State:
    return {"step1": "did step 1"}


def step2(state: State) -> State:
    return {"step2": "did step 2"}


def synthesize(state: State) -> State:
    return {"result": "final result"}


def build():
    g = StateGraph(State)
    for name, fn, prompt in [
        ("plan", plan, "Draft a plan."),
        ("step1", step1, "Execute step 1."),
        ("step2", step2, "Execute step 2."),
        ("synthesize", synthesize, "Synthesize the result."),
    ]:
        g.add_node(name, fn, metadata={"model": _MODEL, "system_prompt": prompt})
    g.add_edge(START, "plan")
    g.add_edge("plan", "step1")
    g.add_edge("step1", "step2")
    g.add_edge("step2", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile()


INPUTS = [
    {"goal": "ship a landing page"},
    {"goal": "write a launch email"},
]

graph = build()
