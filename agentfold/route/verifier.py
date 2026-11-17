"""Confidence / self-check signals that trigger cascade escalation (ROUTER_PROJECT.md §4).

A ``Verifier`` inspects (query, cheap answer) and returns a ``Verdict``; the cascade
policy escalates to a higher tier when it is not confident. Two kinds:

  * heuristic  — zero-cost signals (empty / too-short / hedging answer). No LLM.
  * llm        — a small self-check call ("is this answer correct? YES/NO"); its tokens
                 go through ``BudgetedClient`` and are counted in the saving (hard rule #2).

Both obey the same callable signature so a policy can take either (or a test stub).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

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
        before = client.spent_usd
        resp = client.call(
            model=model, system=system,
            messages=[{"role": "user", "content":
                       f"Question: {query}\nProposed answer: {answer}\n"
                       "Is the proposed answer correct and complete? Reply YES or NO."}],
            label=label,
        )
        cost = client.spent_usd - before
        text = resp.text.strip().lower()
        confident = text.startswith("yes")
        return Verdict(confident, f"llm:{text[:12]}", cost_usd=cost)
    return verify
