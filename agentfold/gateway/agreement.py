"""Agreement judges: does the cheap answer agree with the full answer?

This is the QUALITY signal. In shadow mode the gateway runs BOTH tiers, so it can
compare them and report not just cost saving but how often routing-to-cheap would
have matched the full model — measured on the tenant's own traffic. That is what
makes a saving trustworthy enough to flip from shadow to active.

Two judges, same signature ``(query, cheap_answer, full_answer) -> AgreementVerdict``:
  * heuristic — free, no LLM. Normalized exact / final-number / whole-word match.
    Strict on free-form text, but still a text heuristic, not proof of equivalence.
  * llm — a small YES/NO equivalence call (metered). More accurate on free-form.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agentfold.llm.pricing import cost_usd

# (query, cheap_answer, full_answer) -> AgreementVerdict
Agreement = Callable[[str, str, str], "AgreementVerdict"]


@dataclass
class AgreementVerdict:
    agree: bool
    reason: str
    cost_usd: float = 0.0  # tokens the judge itself spent (0 for heuristic)


def _norm(s: str) -> str:
    """Lowercase, collapse whitespace, strip surrounding punctuation."""
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s.strip(".,!?;:\"'()[]{} ")


def _final_number(s: str) -> float | None:
    nums = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(nums[-1]) if nums else None


_NEGATION = re.compile(r"\b(?:no|not|never|cannot)\b|n't\b")
_BARE_ANSWERS = {"yes", "no", "true", "false"}


def _contains(short: str, long: str) -> bool:
    """Does ``long`` state ``short``, as whole words and without negating it?"""
    if not re.search(rf"(?<!\w){re.escape(short)}(?!\w)", long):
        return False
    if _NEGATION.search(long) and not _NEGATION.search(short):
        return False
    # A bare yes/no or one or two characters only counts as the opening answer.
    if short in _BARE_ANSWERS or len(short) < 3:
        return long.startswith(short)
    return True


def make_heuristic_agreement() -> Agreement:
    """Free agreement check: normalized exact / final-number / whole-word match."""

    def judge(query: str, cheap: str, full: str) -> AgreementVerdict:
        c, f = _norm(cheap), _norm(full)
        if not c or not f:
            return AgreementVerdict(False, "empty")
        if c == f:
            return AgreementVerdict(True, "exact")
        cn, fn = _final_number(cheap), _final_number(full)
        if cn is not None and fn is not None:
            # Two numeric answers are decided by the numbers alone.
            same = cn == fn
            return AgreementVerdict(same, "numeric" if same else "differ")
        short, long = sorted((c, f), key=len)
        if _contains(short, long):
            return AgreementVerdict(True, "contains")
        return AgreementVerdict(False, "differ")

    return judge


_LLM_SYSTEM = (
    "You judge whether two answers to the same question are equivalent in meaning. "
    "Minor wording differences do not matter. Reply with exactly YES or NO."
)


def make_llm_agreement(client: Any, model: str, *, label: str = "gateway:agree") -> Agreement:
    """LLM equivalence judge; its tokens are metered through ``client``."""

    def judge(query: str, cheap: str, full: str) -> AgreementVerdict:
        resp = client.call(
            model=model,
            system=_LLM_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Question: {query}\nAnswer A: {cheap}\nAnswer B: {full}\n"
                        "Are A and B equivalent? Reply YES or NO."
                    ),
                }
            ],
            label=label,
        )
        cost = cost_usd(model, resp.usage, getattr(client, "prices", None))
        agree = resp.text.strip().lower().startswith("yes")
        return AgreementVerdict(agree, f"llm:{resp.text.strip()[:8]}", cost_usd=cost)

    return judge
