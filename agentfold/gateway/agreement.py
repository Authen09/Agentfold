"""Agreement judges: does the cheap answer agree with the full answer?

This is the QUALITY signal. In shadow mode the gateway runs BOTH tiers, so it can
compare them and report not just cost saving but how often routing-to-cheap would
have matched the full model — measured on the tenant's own traffic. That is what
makes a saving trustworthy enough to flip from shadow to active.

Two judges, same signature ``(query, cheap_answer, full_answer) -> AgreementVerdict``:
  * heuristic — free, no LLM. Normalized exact / containment / final-number match.
    A CONSERVATIVE lower bound: it under-counts agreement on free-form text (strict),
    so it never overstates quality.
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


def _final_number(s: str) -> str | None:
    nums = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return nums[-1] if nums else None


def make_heuristic_agreement() -> Agreement:
    """Free agreement check: normalized exact / containment / final-number match."""

    def judge(query: str, cheap: str, full: str) -> AgreementVerdict:
        c, f = _norm(cheap), _norm(full)
        if not c or not f:
            return AgreementVerdict(False, "empty")
        if c == f:
            return AgreementVerdict(True, "exact")
        if c in f or f in c:
            return AgreementVerdict(True, "contains")
        cn, fn = _final_number(cheap), _final_number(full)
        if cn is not None and cn == fn:
            return AgreementVerdict(True, "numeric")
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
