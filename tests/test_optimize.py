"""Thin optimizer: selective-compilation search (Phase 8), offline via FakeLLM."""

from __future__ import annotations

import pytest

from agentfold.importers.langgraph import import_graph
from agentfold.llm.client import BudgetedClient
from agentfold.llm.fake import FakeLLM
from agentfold.llm.types import LLMResponse, Usage
from agentfold.optimize import optimize

pytest.importorskip("langgraph.graph")

from examples.graphs import linear  # noqa: E402

_HAIKU = "claude-haiku-5-5"


def _factory(tmp_path):
    counter = {"i": 0}

    def make():
        counter["i"] += 1
        return BudgetedClient(FakeLLM(), max_usd=1e9, log_path=tmp_path / f"c{counter['i']}.jsonl")

    return make


def test_no_quality_signal_keeps_compile_only(tmp_path) -> None:
    # Under FakeLLM, quality is identical across configs, so the cheapest config
    # (fully compiled) wins — the optimizer should not add pointless fallbacks.
    result = optimize(
        import_graph(linear.graph), [{"input": {"topic": "x"}}],
        make_client=_factory(tmp_path), model=_HAIKU, metric=lambda a, e: 1.0,
        alpha=1.0, beta=1.0,
    )
    assert result.best.fallback_nodes == frozenset()
    assert result.stopped_reason == "converged"
    assert result.beats_compile_only is False


class _QualityDropLLM:
    """Compiling (cache=True) degrades the answer; falling back (cache=False) fixes it."""

    def complete(self, *, model, system, messages, cache=False):
        text = "wrong" if cache else "correct"
        return LLMResponse(text=text, model=model, usage=Usage(input_tokens=10, output_tokens=5))


def test_optimizer_recovers_quality_by_falling_back(tmp_path) -> None:
    def make():
        return BudgetedClient(_QualityDropLLM(), max_usd=1e9, log_path=tmp_path / "q.jsonl")

    result = optimize(
        import_graph(linear.graph),
        [{"input": {"topic": "x"}, "reference": "correct"}],
        make_client=make, model=_HAIKU,
        metric=lambda a, e: float(a == "correct"),
        alpha=10.0, beta=1.0,  # weight quality heavily
    )
    # compile-only answers "wrong" (quality 0); the optimizer finds a config that
    # recovers quality and beats it.
    assert result.compile_only.quality == 0.0
    assert result.best.quality == 1.0
    assert result.beats_compile_only is True
    # the last node (whose output is scored) must be a fallback to recover quality
    assert "review" in result.best.fallback_nodes


def test_hard_spend_limit_stops_search(tmp_path) -> None:
    # A tiny global budget: the two baselines run, then the search halts.
    result = optimize(
        import_graph(linear.graph), [{"input": {"topic": "x"}}],
        make_client=_factory(tmp_path), model=_HAIKU, metric=lambda a, e: 1.0,
        max_total_usd=1e-9,
    )
    assert result.stopped_reason == "budget"
    assert result.best.fallback_nodes == frozenset()  # never got past compile-only


def test_max_rounds_is_capped(tmp_path) -> None:
    # Quality strictly increases with each added fallback -> it would keep going;
    # max_rounds bounds it.
    class _MoreFallbackBetter:
        def complete(self, *, model, system, messages, cache=False):
            text = "correct" if not cache else "wrong"
            return LLMResponse(text=text, model=model, usage=Usage(input_tokens=5, output_tokens=5))

    def make():
        return BudgetedClient(_MoreFallbackBetter(), max_usd=1e9, log_path=tmp_path / "m.jsonl")

    result = optimize(
        import_graph(linear.graph), [{"input": {"topic": "x"}, "reference": "correct"}],
        make_client=make, model=_HAIKU, metric=lambda a, e: float(a == "correct"),
        alpha=10.0, beta=0.0, max_rounds=1,
    )
    assert result.rounds <= 1


def test_result_as_dict_is_jsonable(tmp_path) -> None:
    result = optimize(
        import_graph(linear.graph), [{"input": {"topic": "x"}}],
        make_client=_factory(tmp_path), model=_HAIKU, metric=lambda a, e: 1.0,
    )
    d = result.as_dict()
    assert "beats_compile_only" in d and "stopped_reason" in d
