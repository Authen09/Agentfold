"""Importing and tracing LangGraph graphs whose nodes are real LLM agents.

The example graphs in ``examples/graphs`` are pure Python by design. These tests
close that gap: the nodes here actually call an LLM through the budgeted client.

Offline tests use ``FakeLLM`` (deterministic, no network, no key) and always run.
The ``@pytest.mark.live`` test drives the real Anthropic provider and is skipped
unless ``--live`` is passed and an API key is present.
"""

from __future__ import annotations

import os
from typing import Any, TypedDict

import pytest

from agentfold.importers.langgraph import import_graph
from agentfold.llm.client import BudgetedClient
from agentfold.llm.fake import FakeLLM
from agentfold.trace import trace_runs

pytest.importorskip("langgraph.graph")
from langgraph.graph import END, START, StateGraph  # noqa: E402


class _S(TypedDict, total=False):
    topic: str
    draft: str
    final: str


def _build_llm_graph(client: BudgetedClient) -> Any:
    """A writer -> editor pipeline whose nodes call an LLM via the client."""

    def writer(state: _S) -> _S:
        r = client.call(
            model="claude-haiku-5-5",
            system="You write a draft.",
            messages=[{"role": "user", "content": state["topic"]}],
        )
        return {"draft": r.text}

    def editor(state: _S) -> _S:
        r = client.call(
            model="claude-haiku-5-5",
            system="You polish the draft.",
            messages=[{"role": "user", "content": state["draft"]}],
        )
        return {"final": r.text}

    g = StateGraph(_S)
    g.add_node(
        "writer", writer,
        metadata={"model": "claude-haiku-5-5", "system_prompt": "You write a draft."},
    )
    g.add_node(
        "editor", editor,
        metadata={"model": "claude-haiku-5-5", "system_prompt": "You polish the draft."},
    )
    g.add_edge(START, "writer")
    g.add_edge("writer", "editor")
    g.add_edge("editor", END)
    return g.compile()


def test_import_llm_graph_reads_structure_without_calling_llm(tmp_path) -> None:
    fake = FakeLLM()
    client = BudgetedClient(fake, log_path=tmp_path / "runs.jsonl")
    app = _build_llm_graph(client)

    wf = import_graph(app)

    assert set(wf.nodes) == {"writer", "editor"}
    assert wf.entry == "writer"
    assert wf.finish == ["editor"]
    assert {(e.src, e.dst) for e in wf.static_edges} == {("writer", "editor")}
    assert wf.nodes["writer"].model == "claude-haiku-5-5"
    assert wf.nodes["editor"].system_prompt == "You polish the draft."
    # Import reads graph structure only — it must not execute any node.
    assert fake.calls == 0
    assert client.n_calls == 0


def test_trace_llm_graph_runs_nodes_offline(tmp_path) -> None:
    fake = FakeLLM()
    client = BudgetedClient(fake, log_path=tmp_path / "runs.jsonl")
    app = _build_llm_graph(client)

    res = trace_runs(app, [{"topic": "otters"}])

    assert res.paths == [["writer", "editor"]]
    assert res.errors == []
    # Tracing actually ran both LLM-backed nodes, through the budgeted client.
    assert fake.calls == 2
    assert client.n_calls == 2
    assert client.spent_usd >= 0.0


@pytest.mark.live
def test_import_and_trace_llm_graph_live(tmp_path) -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set")
    from agentfold.llm.anthropic import AnthropicProvider

    client = BudgetedClient(
        AnthropicProvider(), max_usd=0.50, log_path=tmp_path / "runs.jsonl"
    )
    app = _build_llm_graph(client)

    wf = import_graph(app)
    assert wf.entry == "writer" and wf.finish == ["editor"]

    res = trace_runs(app, [{"topic": "Write one sentence about sea otters."}])
    assert res.paths == [["writer", "editor"]]
    assert client.n_calls == 2
    assert client.spent_usd > 0.0  # a real call cost real money
