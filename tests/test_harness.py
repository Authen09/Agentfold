"""Harness tests under FakeLLM: compiled mode should cache the growing prefix,
separate mode mostly should not. (Directional check of the Phase 1 hypothesis in
the simulator — the real magnitude is what the live run measures.)"""

from __future__ import annotations

from agentfold.bench.harness import _parse_verdict, compare, run_compiled, run_separate
from agentfold.bench.workflows import WORKFLOWS, reflection_workflow
from agentfold.llm.client import BudgetedClient
from agentfold.llm.fake import FakeLLM

MODEL = "claude-haiku-5-5"


def _client(tmp_path):
    return BudgetedClient(FakeLLM(), max_usd=1000.0, log_path=tmp_path / "r.jsonl")


def test_both_modes_run_all_steps(tmp_path) -> None:
    wf = reflection_workflow()
    client = _client(tmp_path)
    task = wf.dataset[0]
    comp = run_compiled(wf, task, client, MODEL)
    sep = run_separate(wf, task, client, MODEL)
    assert len(comp.outputs) == len(wf.steps)
    assert len(sep.outputs) == len(wf.steps)
    assert comp.n_calls == sep.n_calls == len(wf.steps)


def test_compiled_caches_prefix_separate_does_not(tmp_path) -> None:
    wf = reflection_workflow()
    task = wf.dataset[0]

    c1 = _client(tmp_path)
    comp = run_compiled(wf, task, c1, MODEL)
    c1.provider.reset_cache()
    sep = run_separate(wf, task, c1, MODEL)

    # Compiled reuses the growing prefix -> real cache reads after step 1.
    assert comp.usage.cache_read_tokens > 0
    # Separate rebuilds per-agent prefixes -> no cross-step cache reuse.
    assert sep.usage.cache_read_tokens == 0


def test_fair_baseline_pays_no_cache_write(tmp_path) -> None:
    """The default separate baseline must not incur cache-write premiums for
    caches it never reads back (that would unfairly inflate its cost)."""
    wf = reflection_workflow()
    sep = run_separate(wf, wf.dataset[0], _client(tmp_path), MODEL)
    assert sep.usage.cache_write_tokens == 0
    assert sep.usage.cache_read_tokens == 0


def test_parse_verdict() -> None:
    # Bare-token fallback (terse replies).
    assert _parse_verdict("FIRST") == "FIRST"
    assert _parse_verdict("I think the second answer") == "SECOND"
    assert _parse_verdict("EQUAL quality") == "EQUAL"
    assert _parse_verdict("FIRST or SECOND?") == "UNCERTAIN"  # two tokens, no marker
    assert _parse_verdict("no idea") == "UNCERTAIN"


def test_parse_verdict_marker_wins_over_prose() -> None:
    # A VERDICT: marker is read even when the reasoning before it names both sides.
    assert (
        _parse_verdict("The FIRST is wordy; the SECOND is tighter.\nVERDICT: SECOND")
        == "SECOND"
    )
    assert _parse_verdict("Both are close.\nVERDICT: EQUAL") == "EQUAL"
    assert _parse_verdict("verdict: first") == "FIRST"  # case-insensitive


def test_compare_with_judge_populates_quality(tmp_path) -> None:
    wf = reflection_workflow()
    client = _client(tmp_path)
    cmp = compare(wf, client, MODEL, n_examples=3, trials=1, judge=True)
    # One judgement per example; counts sum to n_examples*trials.
    assert cmp.n_judged == 3
    assert set(cmp.quality) <= {"compiled_better", "equal", "compiled_worse", "uncertain"}
    assert 0.0 <= cmp.quality_no_loss_pct <= 100.0


def test_compiled_cheaper_input_than_separate(tmp_path) -> None:
    """Across all three workflows, compiled should move input tokens from
    full-price input into cache reads, lowering effective input cost."""
    for name, wf in WORKFLOWS.items():
        client = _client(tmp_path)
        cmp = compare(wf, client, MODEL, n_examples=3, trials=1)
        # Compiled shifts input tokens into cache reads.
        assert cmp.compiled.usage.cache_read_tokens > cmp.separate.usage.cache_read_tokens, name
        # Full-price (uncached) input tokens are lower under compiled.
        assert cmp.compiled.usage.input_tokens < cmp.separate.usage.input_tokens, name
        # Net cost savings is positive in the simulator.
        assert cmp.cost_savings_pct > 0, name
