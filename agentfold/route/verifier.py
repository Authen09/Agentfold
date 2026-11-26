"""Confidence / self-check signals that trigger cascade escalation (ROUTER_PROJECT.md §4).

A ``Verifier`` inspects (query, cheap answer) and returns a ``Verdict``; the cascade
policy escalates to a higher tier when it is not confident. Two kinds:

  * heuristic  — zero-cost signals (empty / too-short / hedging answer). No LLM.
  * llm        — a small self-check call ("is this answer correct? YES/NO"); its tokens
                 go through ``BudgetedClient`` and are counted in the saving (hard rule #2).

Both obey the same callable signature so a policy can take either (or a test stub).
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agentfold.llm.pricing import cost_usd

# A verifier maps (query, answer) -> Verdict.
Verifier = Callable[[str, str], "Verdict"]

_HEDGES = (
    "i don't know", "i do not know", "not sure", "unsure", "cannot determine",
    "can't determine", "no idea", "unable to", "i'm not certain",
)

_VERIFY_SYSTEM = (
    "You check whether a proposed answer to a question is correct and complete. "
    "Reply with exactly YES or NO."
)


@dataclass
class Verdict:
    confident: bool
    reason: str
    cost_usd: float = 0.0  # tokens the verifier itself spent (0 for heuristic)
    score: float | None = None  # 0-100 graded confidence (scored verifier only)


_SCORE_SYSTEM = (
    "You rate how confident you are that a proposed answer to a question is correct, "
    "on a scale from 0 (certainly wrong) to 100 (certainly correct). Reply with ONLY an integer."
)


def make_heuristic_verifier(
    *, min_len: int = 1, hedges: tuple[str, ...] = _HEDGES
) -> Verifier:
    """Zero-cost verifier: low-confidence on an empty, too-short, or hedging answer."""
    def verify(query: str, answer: str) -> Verdict:
        a = answer.strip()
        if not a:
            return Verdict(False, "empty")
        if len(a) < min_len:
            return Verdict(False, "too-short")
        low = a.lower()
        for h in hedges:
            if h in low:
                return Verdict(False, f"hedge:{h}")
        return Verdict(True, "ok")
    return verify


def make_llm_verifier(
    client: Any,
    model: str,
    *,
    label: str = "route:verify",
    system: str = _VERIFY_SYSTEM,
) -> Verifier:
    """Self-check verifier: ask ``model`` YES/NO; count its tokens via ``client``."""
    def verify(query: str, answer: str) -> Verdict:
        resp = client.call(
            model=model, system=system,
            messages=[{"role": "user", "content":
                       f"Question: {query}\nProposed answer: {answer}\n"
                       "Is the proposed answer correct and complete? Reply YES or NO."}],
            label=label,
        )
        # Price from THIS call's usage (not a spent_usd delta) so cost attribution
        # stays correct when the client serves requests concurrently.
        cost = cost_usd(model, resp.usage, getattr(client, "prices", None))
        text = resp.text.strip().lower()
        confident = text.startswith("yes")
        return Verdict(confident, f"llm:{text[:12]}", cost_usd=cost)
    return verify


def make_scored_verifier(
    client: Any,
    model: str,
    *,
    threshold: float = 50.0,
    label: str = "route:score",
    system: str = _SCORE_SYSTEM,
) -> Verifier:
    """Graded self-check: ask ``model`` for a 0-100 confidence, escalate below ``threshold``.

    The ``score`` lets Phase 8 calibrate the escalation threshold against logged outcomes,
    instead of the binary YES/NO verifier's fixed (over-eager) escalation.
    """
    def verify(query: str, answer: str) -> Verdict:
        resp = client.call(
            model=model, system=system,
            messages=[{"role": "user", "content":
                       f"Question: {query}\nProposed answer: {answer}\n"
                       "Confidence (0-100) that the answer is correct:"}],
            label=label,
        )
        # Price from this call's usage (concurrency-correct), not a spent_usd delta.
        cost = cost_usd(model, resp.usage, getattr(client, "prices", None))
        m = re.search(r"\d+(?:\.\d+)?", resp.text)
        score = max(0.0, min(100.0, float(m.group()))) if m else 0.0
        return Verdict(score >= threshold, f"score:{score:.0f}", cost_usd=cost, score=score)
    return verify
