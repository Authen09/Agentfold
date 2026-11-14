"""Phase 5 eval harness: separate vs compiled, cost savings, and the gate."""

from __future__ import annotations

import pytest

from agentfold.bench.eval import ModeStats, bench, check_gate
from agentfold.bench.metrics import constant, contains, exact_match, load_dataset
from agentfold.importers.langgraph import import_graph
from agentfold.llm.client import BudgetedClient
from agentfold.llm.fake import FakeLLM
from agentfold.llm.types import LLMResponse, Usage

pytest.importorskip("langgraph.graph")

from examples.graphs import linear  # noqa: E402

_HAIKU = "claude-haiku-5-5"


def _factory(tmp_path):
    counter = {"i": 0}

    def make():
        counter["i"] += 1
        return BudgetedClient(
            FakeLLM(), max_usd=1000.0, log_path=tmp_path / f"c{counter['i']}.jsonl"
        )

    return make


# --- reproduces Phase 1: compiling saves input cost, quality unchanged -------


def test_compiled_saves_input_cost_vs_separate(tmp_path) -> None:
    result = bench(
        import_graph(linear.graph),
        [{"input": {"topic": "otters"}}],
        make_client=_factory(tmp_path),
        model=_HAIKU,
        metric=constant(),
        trials=2,
    )
    # the clean caching metric: compiled reads the growing prefix from cache.
    assert result.compiled.input_usd < result.separate.input_usd
    assert result.input_cost_saved_pct > 0
    # Phase 1 caveat reproduced: total saving is smaller than input saving.
    assert result.total_cost_saved_pct < result.input_cost_saved_pct


def test_savings_are_stable_across_example_count(tmp_path) -> None:
    # Fairness: a per-example cold cache means savings don't balloon as more
    # (identically-structured) examples are added — one example's cache must not
    # subsidize the next.
    def run(n_examples):
        return bench(
            import_graph(linear.graph),
            [{"input": {"topic": f"t{i}"}} for i in range(n_examples)],
            make_client=_factory(tmp_path),
            model=_HAIKU,
            metric=constant(),
        ).input_cost_saved_pct

    one, three = run(1), run(3)
    assert abs(one - three) < 1.0  # stable, not inflated by cross-example reuse


def test_quality_unchanged_under_fake_llm_passes_gate(tmp_path) -> None:
    result = bench(
        import_graph(linear.graph),
        [{"input": {"topic": "x"}}],
        make_client=_factory(tmp_path),
        model=_HAIKU,
        metric=constant(),
    )
    assert result.quality_drop == 0.0
    assert result.gate_passed is True


# --- the regression gate: a deliberately broken compile must trip it ---------


class _QualityDropLLM:
    """Test double: compiling (cache=True) returns a WORSE answer than separate."""

    def complete(self, *, model, system, messages, cache=False):
        text = "wrong" if cache else "correct"
        return LLMResponse(text=text, model=model, usage=Usage(input_tokens=10, output_tokens=5))


def test_gate_fails_when_compiling_degrades_quality(tmp_path) -> None:
    def make():
        return BudgetedClient(_QualityDropLLM(), max_usd=1000.0, log_path=tmp_path / "q.jsonl")

    result = bench(
        import_graph(linear.graph),
        [{"input": {"topic": "x"}, "reference": "correct"}],
        make_client=make,
        model=_HAIKU,
        metric=exact_match(),
        max_quality_drop=0.1,
    )
    assert result.separate.metric_mean == 1.0
    assert result.compiled.metric_mean == 0.0
    assert result.quality_drop == pytest.approx(1.0)
    assert result.gate_passed is False


def test_check_gate_threshold() -> None:
    assert check_gate(0.0, 0.05) is True
    assert check_gate(0.05, 0.05) is True  # exactly at the limit passes
    assert check_gate(0.06, 0.05) is False
    assert check_gate(-0.1, 0.05) is True  # quality improved


# --- metrics + dataset loading ----------------------------------------------


def test_metrics() -> None:
    assert exact_match()("hi", {"reference": "hi"}) == 1.0
    assert exact_match()("hi", {"reference": "bye"}) == 0.0
    assert contains()("well hello there", {"reference": "HELLO"}) == 1.0
    assert contains()("nope", {"reference": "HELLO"}) == 0.0
    assert constant(0.7)("anything", {}) == 0.7


def test_load_dataset_ok(tmp_path) -> None:
    p = tmp_path / "g.jsonl"
    p.write_text('{"input": {"n": 1}}\n\n{"input": {"n": 2}, "reference": "x"}\n')
    rows = load_dataset(p)
    assert len(rows) == 2
    assert rows[1]["reference"] == "x"


def test_load_dataset_rejects_bad_json(tmp_path) -> None:
    p = tmp_path / "bad.jsonl"
    p.write_text("{not json}\n")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_dataset(p)


def test_load_dataset_rejects_empty(tmp_path) -> None:
    p = tmp_path / "empty.jsonl"
    p.write_text("\n\n")
    with pytest.raises(ValueError, match="empty"):
        load_dataset(p)


def test_modestats_as_dict_is_jsonable() -> None:
    s = ModeStats("compiled", 0.9, 10, 20, 0.5, 0.1, 1234, 2.5)
    d = s.as_dict()
    assert d["mode"] == "compiled" and d["metric_mean"] == 0.9


def test_bench_requires_input_key_so_reference_cannot_leak(tmp_path) -> None:
    # Without an explicit "input", a "reference" field would be fed to the model.
    with pytest.raises(ValueError, match="no 'input' key"):
        bench(
            import_graph(linear.graph),
            [{"topic": "x", "reference": "secret answer"}],  # no "input" wrapper
            make_client=_factory(tmp_path),
            model=_HAIKU,
            metric=exact_match(),
        )


def test_trials_must_be_positive(tmp_path) -> None:
    with pytest.raises(ValueError, match="trials must be >= 1"):
        bench(
            import_graph(linear.graph),
            [{"input": {"topic": "x"}}],
            make_client=_factory(tmp_path),
            model=_HAIKU,
            metric=constant(),
            trials=0,
        )
