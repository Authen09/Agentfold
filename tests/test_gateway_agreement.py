"""Agreement judges: the shadow-mode quality signal (cheap-vs-full)."""

from __future__ import annotations

from agentfold.gateway.agreement import make_heuristic_agreement, make_llm_agreement
from agentfold.llm.types import LLMResponse, Usage

J = make_heuristic_agreement()


def test_exact_and_normalized() -> None:
    assert J("q", "Paris", "Paris").agree
    assert J("q", "Paris.", "  paris ").agree  # normalized


def test_containment() -> None:
    assert J("q", "42", "The answer is 42").agree


def test_numeric_final() -> None:
    assert J("q", "the total is 100", "100 dollars").agree


def test_differ_and_empty() -> None:
    assert not J("q", "Paris", "London").agree
    assert not J("q", "", "x").agree


class _Spy:
    prices = None
    spent_usd = 0.0

    def __init__(self, text):
        self._text = text

    def call(self, **kw):
        return LLMResponse(text=self._text, model=kw["model"], usage=Usage(output_tokens=1))


def test_llm_agreement_yes_no() -> None:
    yes = make_llm_agreement(_Spy("YES"), "claude-haiku-5-5")("q", "a", "b")
    assert yes.agree and yes.cost_usd >= 0
    no = make_llm_agreement(_Spy("NO"), "claude-haiku-5-5")("q", "a", "b")
    assert not no.agree
