"""Router Phase 3: cascade (run cheap, verify, escalate) + verifier (FakeLLM, offline).

Acceptance (ROUTER_PROJECT.md Phase 3): a low-confidence query escalates exactly once to
the next rank; a high-confidence query never escalates; total logged cost = cheap pass +
escalation only when triggered; the budget cap still halts with BudgetExceeded.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agentfold.llm.client import BudgetedClient
from agentfold.llm.fake import FakeLLM
from agentfold.llm.types import BudgetExceeded, LLMResponse, Usage
from agentfold.route import tiers as T
from agentfold.route import verifier as V
from agentfold.route.policy import CascadePolicy


def _client(tmp_path: Path, *, max_usd: float = 10.0, output_tokens: int = 40) -> BudgetedClient:
    return BudgetedClient(FakeLLM(output_tokens=output_tokens), max_usd=max_usd,
                          log_path=tmp_path / "r.jsonl")


def _tiers(client: BudgetedClient, *, three: bool = False) -> list[T.RouteTier]:
    ts = [
        T.make_llm_tier("cheap", 0, client=client, model="claude-haiku-5-5"),
        T.make_llm_tier("full", 2, client=client, model="claude-sonnet-5-5"),
    ]
    if three:
        ts.insert(1, T.make_llm_tier("mid", 1, client=client, model="claude-opus-5-5"))
    return ts


def _reject(*bad_models: str) -> V.Verifier:
    """Stub verifier: low-confidence iff the answer came from one of bad_models."""
    def verify(query: str, answer: str) -> V.Verdict:
        return V.Verdict(confident=not any(m in answer for m in bad_models), reason="stub")
    return verify


# --- heuristic verifier (no LLM) ----------------------------------------------


def test_heuristic_verifier_flags_empty_and_hedges() -> None:
    v = V.make_heuristic_verifier()
    assert v("q", "42").confident is True
    assert v("q", "   ").confident is False
    assert v("q", "I don't know the answer").confident is False
    assert v("q", "").cost_usd == 0.0  # no LLM spend


# --- cascade behavior ---------------------------------------------------------


def test_cascade_high_confidence_never_escalates(tmp_path: Path) -> None:
    client = _client(tmp_path)
    policy = CascadePolicy(_tiers(client), verifier=_reject())  # accepts everything
    res = policy.route("2+2?")
    assert res.decision.tier == "cheap"
    assert res.decision.escalated_from is None
    assert "claude-haiku-5-5" in res.answer
    assert client.n_calls == 1  # no wasted FULL call


def test_cascade_low_confidence_escalates_once_to_next_rank(tmp_path: Path) -> None:
    client = _client(tmp_path)
    policy = CascadePolicy(_tiers(client, three=True), verifier=_reject("claude-haiku-5-5"))
    res = policy.route("2+2?")
    # cheap(haiku) rejected -> escalate to the NEXT rank (mid), which is accepted; stop.
    assert res.decision.tier == "mid"
    assert res.decision.escalated_from == "cheap"
    assert client.n_calls == 2  # exactly one escalation; did NOT reach full


def test_cascade_accepts_last_tier_even_if_low_confidence(tmp_path: Path) -> None:
    client = _client(tmp_path)
    # reject every model: cheap rejected -> full rejected but it's the last rank -> accept.
    reject_all = _reject("claude-haiku-5-5", "claude-sonnet-5-5")
    policy = CascadePolicy(_tiers(client), verifier=reject_all)
    res = policy.route("2+2?")
    assert res.decision.tier == "full"
    assert res.decision.reason == "cascade:last-tier"
    assert client.n_calls == 2


def test_cascade_budget_cap_halts(tmp_path: Path) -> None:
    # huge per-call usage under a tiny cap: the first tier call trips the budget.
    client = _client(tmp_path, max_usd=0.0001, output_tokens=1_000_000)
    policy = CascadePolicy(_tiers(client), verifier=_reject("claude-haiku-5-5"))
    with pytest.raises(BudgetExceeded):
        policy.route("2+2?")


# --- llm verifier (scripted provider) -----------------------------------------


class _Script:
    def __init__(self, text: str) -> None:
        self.text = text

    def complete(self, *, model: str, system: str | None, messages: object,
                 cache: bool = False, stop_sequences: object = None) -> LLMResponse:
        return LLMResponse(text=self.text, model=model,
                           usage=Usage(input_tokens=30, output_tokens=1))


def test_llm_verifier_parses_yes_no_and_counts_cost(tmp_path: Path) -> None:
    yes = BudgetedClient(_Script("YES"), max_usd=1.0, log_path=tmp_path / "y.jsonl")
    v_yes = V.make_llm_verifier(yes, "claude-haiku-5-5")
    verdict = v_yes("q", "42")
    assert verdict.confident is True and verdict.cost_usd > 0  # its tokens are counted

    no = BudgetedClient(_Script("NO, that is wrong"), max_usd=1.0, log_path=tmp_path / "n.jsonl")
    assert V.make_llm_verifier(no, "claude-haiku-5-5")("q", "42").confident is False
