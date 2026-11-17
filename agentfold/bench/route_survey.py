"""Phase 0 headroom survey: run a labeled QA set at CHEAP and at FULL.

Measurement tooling (ROUTER_PROJECT.md Phase 0 is "no product code"): for each
labeled question, ask a CHEAP model and a FULL model, grade both deterministically,
and report the fraction of queries where CHEAP already matches FULL quality — the
savings headroom for a per-query router.

Reuses agentfold's budgeted client, pricing, and JSONL loader (hard rule #1). Every
call goes through ``BudgetedClient``, so CHEAP and FULL token costs are measured, and
the grader's verdict sits beside every cost (hard rule #9).

headroom = fraction of items where CHEAP loses nothing vs FULL
         = 1 - (fraction where FULL is right and CHEAP is wrong)
If headroom is high, most queries can be served cheap without a quality loss.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from agentfold.llm.pricing import ModelPrice, cost_breakdown

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s.]")

Grader = Callable[[str, str], bool]
# A grader that sees the whole example dict (needed for per-item kind/choices, e.g. the
# mixed task set, where grading dispatches on example["kind"]).
ExampleGrader = Callable[[str, dict[str, Any]], bool]

_DEFAULT_SYSTEM = "Answer with only the final answer, as briefly as possible. No explanation."


def normalize(s: str) -> str:
    """Lowercase, strip punctuation (keep decimal points), collapse whitespace."""
    return _WS.sub(" ", _PUNCT.sub("", s.lower())).strip()


_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _as_number(s: str) -> float | None:
    try:
        return float(s.replace(",", "").strip().rstrip("."))
    except (ValueError, AttributeError):
        return None


def _numbers(s: str) -> list[float]:
    return [float(x) for x in _NUM.findall(s.replace(",", ""))]


def qa_correct(answer: str, reference: str) -> bool:
    """Deterministic grader.

    If the reference is a number, the answer is correct iff that number appears as a
    standalone number TOKEN in the answer (so "40" matches "40 km/h" but not "140"
    or "17" matching "170" — substring matching would false-positive on short
    numbers). Otherwise the normalized reference must appear in the normalized answer.
    """
    rn = _as_number(reference)
    if rn is not None:
        return any(abs(n - rn) < 1e-9 for n in _numbers(answer))
    ref = normalize(reference)
    return bool(ref) and ref in normalize(answer)


@dataclass
class ItemResult:
    id: str
    cheap_correct: bool
    full_correct: bool
    cheap_answer: str = ""
    full_answer: str = ""

    @property
    def needs_full(self) -> bool:
        return self.full_correct and not self.cheap_correct

    @property
    def cheap_matches_full(self) -> bool:
        # CHEAP loses nothing: it's right, or FULL is wrong too.
        return self.cheap_correct or not self.full_correct


@dataclass
class SurveyResult:
    cheap_model: str
    full_model: str
    items: list[ItemResult] = field(default_factory=list)
    cheap_usd: float = 0.0
    full_usd: float = 0.0
    cheap_input_usd: float = 0.0
    full_input_usd: float = 0.0

    @property
    def n(self) -> int:
        return len(self.items)

    def _frac(self, pred: Callable[[ItemResult], bool]) -> float:
        return (sum(1 for it in self.items if pred(it)) / self.n) if self.n else 0.0

    @property
    def cheap_quality(self) -> float:
        return self._frac(lambda it: it.cheap_correct)

    @property
    def full_quality(self) -> float:
        return self._frac(lambda it: it.full_correct)

    @property
    def headroom(self) -> float:
        """Fraction where CHEAP already matches FULL quality (the savings headroom)."""
        return self._frac(lambda it: it.cheap_matches_full)

    @property
    def needs_full(self) -> float:
        """Fraction that genuinely needs FULL (FULL right, CHEAP wrong)."""
        return self._frac(lambda it: it.needs_full)

    @property
    def cost_ratio(self) -> float:
        """FULL cost / CHEAP cost over the same queries (how much pricier FULL is)."""
        return (self.full_usd / self.cheap_usd) if self.cheap_usd else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "cheap_model": self.cheap_model,
            "full_model": self.full_model,
            "n": self.n,
            "cheap_quality": round(self.cheap_quality, 4),
            "full_quality": round(self.full_quality, 4),
            "headroom": round(self.headroom, 4),
            "needs_full": round(self.needs_full, 4),
            "cheap_usd": round(self.cheap_usd, 6),
            "full_usd": round(self.full_usd, 6),
            "cost_ratio": round(self.cost_ratio, 2),
        }


def _question_of(example: dict[str, Any]) -> str:
    if "question" in example:
        return str(example["question"])
    inp = example.get("input")
    if isinstance(inp, dict) and "question" in inp:
        return str(inp["question"])
    raise ValueError(f"survey example has no 'question': {example!r}")


def run_survey(
    dataset: list[dict[str, Any]],
    *,
    make_client: Any,
    cheap_model: str,
    full_model: str,
    grader: Grader = qa_correct,
    example_grader: ExampleGrader | None = None,
    system: str = _DEFAULT_SYSTEM,
    reference_key: str = "answer",
    prices: dict[str, ModelPrice] | None = None,
) -> SurveyResult:
    """Run each labeled question at CHEAP and FULL; grade; measure cost per tier.

    ``make_client`` is a zero-arg factory returning a fresh budgeted client (one per
    tier, so each tier's spend is isolated). Each example is ``{"question", "answer",
    "id"?}``.

    If ``example_grader`` is given, it grades each tier's answer against the whole
    example dict (used for mixed task sets whose grading depends on ``example["kind"]``);
    otherwise the scalar ``grader(answer, reference)`` is used.
    """
    cheap_client, full_client = make_client(), make_client()
    result = SurveyResult(cheap_model=cheap_model, full_model=full_model)

    def ask(client: Any, model: str, question: str) -> str:
        resp = client.call(
            model=model, system=system,
            messages=[{"role": "user", "content": question}],
            label=f"survey:{model}",
        )
        return resp.text

    for i, ex in enumerate(dataset):
        q = _question_of(ex)
        ref = str(ex.get(reference_key, ""))
        cheap_ans = ask(cheap_client, cheap_model, q)
        full_ans = ask(full_client, full_model, q)
        if example_grader is not None:
            cheap_ok = example_grader(cheap_ans, ex)
            full_ok = example_grader(full_ans, ex)
        else:
            cheap_ok = grader(cheap_ans, ref)
            full_ok = grader(full_ans, ref)
        result.items.append(
            ItemResult(
                id=str(ex.get("id", i)),
                cheap_correct=cheap_ok,
                full_correct=full_ok,
                cheap_answer=cheap_ans,
                full_answer=full_ans,
            )
        )

    result.cheap_usd = cheap_client.spent_usd
    result.full_usd = full_client.spent_usd
    result.cheap_input_usd = cost_breakdown(cheap_model, cheap_client.usage_total, prices)[0]
    result.full_input_usd = cost_breakdown(full_model, full_client.usage_total, prices)[0]
    return result
