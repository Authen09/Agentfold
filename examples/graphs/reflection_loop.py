"""Example 4: a cyclic reflection loop (draft -> critique -> revise -> ...).

The archetypal agent pattern that earlier examples lacked: a *cycle*. ``critique``
either routes back to ``revise`` (which loops to ``critique`` again) or finishes.
Nodes are pure Python so the loop terminates deterministically.

This exercises three things the linear/branching examples do not:
  - a back-edge (``revise -> critique``) — a real cycle in the IR;
  - a conditional node that is BOTH a router and a finish point (``critique``
    routes to ``revise`` or to END);
  - a router with a static path map whose targets include END.

Expected IR: 3 nodes; entry ``draft``; finish ``[critique]`` (it can route to
END); static edges ``draft->critique`` and ``revise->critique``; one conditional
edge at ``critique`` with target ``{revise}`` (END is a finish, not a target) and
provenance ``"static"``.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

_MAX_REVISIONS = 2


class State(TypedDict, total=False):
    text: str
    revisions: int


def draft(state: State) -> State:
    return {"text": "draft v0", "revisions": 0}


def critique(state: State) -> State:
    # Pure/deterministic: just carries state; the gate reads revisions.
    return state


def revise(state: State) -> State:
    return {"text": f"draft v{state['revisions'] + 1}", "revisions": state["revisions"] + 1}


def gate(state: State) -> str:
    return "revise" if state["revisions"] < _MAX_REVISIONS else "finish"


def build():
    g = StateGraph(State)
    g.add_node("draft", draft)
    g.add_node("critique", critique)
    g.add_node("revise", revise)
    g.add_edge(START, "draft")
    g.add_edge("draft", "critique")
    g.add_conditional_edges("critique", gate, {"revise": "revise", "finish": END})
    g.add_edge("revise", "critique")  # back-edge -> cycle
    return g.compile()


TRACE_INPUTS = [{}]

graph = build()
