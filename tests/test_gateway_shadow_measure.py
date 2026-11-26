"""G1 shadow-measure core (offline, FakeLLM): would-be saving + row data."""

from __future__ import annotations

from agentfold.gateway.agreement import make_heuristic_agreement
from agentfold.gateway.shadow_measure import load_prompts, measure
from agentfold.llm.client import BudgetedClient
from agentfold.llm.fake import FakeLLM
from agentfold.route.verifier import Verdict, make_heuristic_verifier

CHEAP = "claude-haiku-5-5"
FULL = "claude-sonnet-5-5"


def _client(tmp_path):
    return BudgetedClient(FakeLLM(), log_path=tmp_path / "g.jsonl", max_usd=100.0)


def _prompts():
    return [(None, [{"role": "user", "content": q}]) for q in ("a?", "bb?", "ccc?")]


def test_measure_reports_positive_saving_when_cheap_accepted(tmp_path) -> None:
    summary, rows = measure(
        _client(tmp_path), _prompts(), cheap_model=CHEAP, full_model=FULL,
        verifier=make_heuristic_verifier(),  # trusts the (non-empty) fake answers
    )
    assert summary.n == 3
    # Cheap accepted on all -> would-be is cheaper than always-full -> saving > 0.
    assert summary.always_full_usd > summary.would_be_usd
    assert summary.saving_usd > 0
    assert 0 < summary.saving_pct <= 100
    assert summary.escalation_rate == 0.0
    assert all(r["would_be_tier"] == "cheap" for r in rows)
    # Rows carry costs only, never prompt content.
    assert "content" not in rows[0] and "prompt" not in rows[0]


def test_measure_reports_agreement(tmp_path) -> None:
    summary, rows = measure(
        _client(tmp_path), _prompts(), cheap_model=CHEAP, full_model=FULL,
        verifier=make_heuristic_verifier(), agreement=make_heuristic_agreement(),
    )
    assert summary.agreement_judged == 3
    assert 0.0 <= summary.agreement_rate <= 1.0
    assert all("would_be_agree" in r for r in rows)


def test_measure_all_escalate_when_verifier_unsure(tmp_path) -> None:
    summary, _ = measure(
        _client(tmp_path), _prompts(), cheap_model=CHEAP, full_model=FULL,
        verifier=lambda _q, _a: Verdict(False, "no"),
    )
    assert summary.escalation_rate == 1.0
    # Escalating everything would cost MORE than always-full (cheap+verify on top),
    # so the honest saving is non-positive — never reported as a gain.
    assert summary.saving_usd <= 0


def test_measure_stops_early_on_budget_cap(tmp_path) -> None:
    # A small cap trips partway; measure must return partial results, not crash.
    client = BudgetedClient(FakeLLM(), log_path=tmp_path / "g.jsonl", max_usd=1e-3)
    summary, rows = measure(
        client, _prompts() * 5, cheap_model=CHEAP, full_model=FULL,
        verifier=make_heuristic_verifier(),
    )
    assert summary.stopped_early is True
    assert summary.n == len(rows)
    assert 0 <= summary.n < 15  # stopped before processing all 15


def test_load_prompts_both_shapes(tmp_path) -> None:
    p = tmp_path / "prompts.jsonl"
    p.write_text(
        '{"prompt": "hello"}\n'
        '{"messages": [{"role": "system", "content": "be terse"}, '
        '{"role": "user", "content": "hi"}]}\n',
        encoding="utf-8",
    )
    prompts = load_prompts(p)
    assert prompts[0] == (None, [{"role": "user", "content": "hello"}], False)
    system, messages, has_tools = prompts[1]
    assert system == "be terse"
    assert messages == [{"role": "user", "content": "hi"}]
    assert has_tools is False


def test_load_prompts_detects_tools() -> None:
    import tempfile
    from pathlib import Path

    p = Path(tempfile.mkdtemp()) / "p.jsonl"
    p.write_text(
        '{"messages": [{"role": "user", "content": "weather?"}], '
        '"tools": [{"type": "function", "function": {"name": "w"}}]}\n',
        encoding="utf-8",
    )
    (_system, _messages, has_tools) = load_prompts(p)[0]
    assert has_tools is True


def test_tool_prompt_measured_as_zero_saving(tmp_path) -> None:
    # A tool-bearing prompt is not routable -> passthrough to full -> zero saving,
    # never counted as a routing win.
    client = _client(tmp_path)
    prompts = [(None, [{"role": "user", "content": "weather?"}], True)]
    summary, rows = measure(
        client, prompts, cheap_model=CHEAP, full_model=FULL,
        verifier=make_heuristic_verifier(),
    )
    assert summary.n == 1
    assert rows[0]["would_be_tier"] == "full"
    assert rows[0]["saving_usd"] == 0.0
    assert summary.saving_usd == 0.0
