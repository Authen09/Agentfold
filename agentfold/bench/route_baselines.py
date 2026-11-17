"""Phase 1 — oracle + baselines measurement (ROUTER_PROJECT.md Phase 1).

Measurement tooling, no product code (tiers/policy are Phase 2). Given per-item
Phase-0 survey data (each query's CHEAP/FULL correctness and true per-call cost),
this computes the strategies the go/no-go gate compares:

  * always-CHEAP / always-FULL    — the two trivial baselines.
  * oracle                        — perfect per-query tier: serve CHEAP whenever it
                                    is right, escalate to FULL otherwise. This is the
                                    best any router could do; its cost at >= FULL
                                    quality is the savings ceiling.
  * naive length / keyword router — a no-LLM heuristic; how much of the ceiling a
                                    dumb rule already captures.
  * random frontier               — the no-information line from always-CHEAP to
                                    always-FULL; a real router is only worth
                                    anything if it beats this.

Cost model: every item carries the REAL measured cost of its CHEAP and FULL calls
(from the budgeted-client log), so a strategy's cost is the exact sum of the per-item
cost of whichever tier it chose — no averaging, no fabrication (hard rule #9).
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# A router decides, per item, whether to escalate to FULL (True) or stay CHEAP (False).
Decider = Callable[["RouteItem"], bool]

# Cheap, no-LLM signal words suggesting a query may need the full model (multi-step
# computation). Deliberately naive — this is the heuristic the learned router must beat.
MATH_KEYWORDS: tuple[str, ...] = (
    "calculate", "compute", "how many", "how much", "total", "sum",
    "average", "percent", "%", "ratio", "solve", "integral", "probability",
)


@dataclass(frozen=True)
class RouteItem:
    """One surveyed query with each tier's measured correctness and cost."""

    id: str
    source: str
    kind: str
    question: str
    answer: str
    cheap_correct: bool
    full_correct: bool
    cheap_usd: float
    full_usd: float

    @property
    def solvable(self) -> bool:
        """At least one tier answers correctly — the oracle can serve it right."""
        return self.cheap_correct or self.full_correct

    @property
    def needs_full(self) -> bool:
        """FULL is right and CHEAP is wrong — a query the router must escalate."""
        return self.full_correct and not self.cheap_correct


def load_route_items(path: str | Path) -> list[RouteItem]:
    """Load the per-item survey artifact (one JSON record per line)."""
    items: list[RouteItem] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        items.append(
            RouteItem(
                id=str(r["id"]),
                source=str(r["source"]),
                kind=str(r["kind"]),
                question=str(r["question"]),
                answer=str(r["answer"]),
                cheap_correct=bool(r["cheap_correct"]),
                full_correct=bool(r["full_correct"]),
                cheap_usd=float(r["cheap_usd"]),
                full_usd=float(r["full_usd"]),
            )
        )
    return items


@dataclass(frozen=True)
class Strategy:
    """The outcome of routing a set of items under one decision rule."""

    name: str
    n: int
    n_correct: int
    cost_usd: float
    n_full: int  # how many items were routed to FULL

    @property
    def quality(self) -> float:
        return self.n_correct / self.n if self.n else 0.0

    @property
    def cost_per_query(self) -> float:
        return self.cost_usd / self.n if self.n else 0.0

    @property
    def full_rate(self) -> float:
        """Fraction of queries escalated to FULL."""
        return self.n_full / self.n if self.n else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n": self.n,
            "n_correct": self.n_correct,
            "quality": round(self.quality, 4),
            "cost_usd": round(self.cost_usd, 6),
            "cost_per_query": round(self.cost_per_query, 8),
            "full_rate": round(self.full_rate, 4),
        }


def evaluate(items: Sequence[RouteItem], decide: Decider, name: str) -> Strategy:
    """Route each item per ``decide``; a FULL route scores/charges FULL, else CHEAP."""
    n_correct = 0
    cost = 0.0
    n_full = 0
    for it in items:
        if decide(it):
            n_full += 1
            cost += it.full_usd
            n_correct += int(it.full_correct)
        else:
            cost += it.cheap_usd
            n_correct += int(it.cheap_correct)
    return Strategy(name=name, n=len(items), n_correct=n_correct, cost_usd=cost, n_full=n_full)


def always_cheap(items: Sequence[RouteItem]) -> Strategy:
    return evaluate(items, lambda it: False, "always-CHEAP")


def always_full(items: Sequence[RouteItem]) -> Strategy:
    return evaluate(items, lambda it: True, "always-FULL")


def oracle(items: Sequence[RouteItem], *, escalate_futile: bool = True) -> Strategy:
    """Perfect per-query router: stay CHEAP when CHEAP is right, else escalate to FULL.

    Serves the cheapest correct tier for every query. For "futile" queries no tier gets
    right, ``escalate_futile=True`` (default) still pays FULL — the fair, conservative
    convention, since a real router can't know a query is futile and would escalate on
    low confidence. ``escalate_futile=False`` serves those CHEAP instead (same quality,
    lower cost): the absolute cost floor. Oracle quality is the cheap-or-full-right
    ceiling either way; the two costs bracket what a perfect router would pay.
    """
    if escalate_futile:
        return evaluate(items, lambda it: not it.cheap_correct, "oracle")
    return evaluate(items, lambda it: it.needs_full, "oracle(cheap-on-futile)")


def by_length(threshold_chars: int) -> Decider:
    """Naive router: escalate to FULL when the question is at least this long."""

    def decide(it: RouteItem) -> bool:
        return len(it.question) >= threshold_chars

    return decide


def by_keyword(keywords: Iterable[str] = MATH_KEYWORDS) -> Decider:
    """Naive router: escalate to FULL when the question contains any signal keyword."""
    kws = tuple(k.lower() for k in keywords)

    def decide(it: RouteItem) -> bool:
        q = it.question.lower()
        return any(k in q for k in kws)

    return decide


def by_word_count(threshold_words: int) -> Decider:
    """Naive router: escalate to FULL when the question has at least this many words."""

    def decide(it: RouteItem) -> bool:
        return len(it.question.split()) >= threshold_words

    return decide


def any_of(*deciders: Decider) -> Decider:
    """Combine deciders: escalate to FULL if ANY of them would (a union heuristic)."""

    def decide(it: RouteItem) -> bool:
        return any(d(it) for d in deciders)

    return decide


def random_point(items: Sequence[RouteItem], full_rate: float) -> tuple[float, float]:
    """Expected (quality, cost) of routing each item to FULL independently w.p. ``full_rate``.

    This traces the no-information line between always-CHEAP (f=0) and always-FULL
    (f=1): both quality and cost are linear in ``full_rate``. A real router must sit
    above/left of this line to be worth anything.
    """
    n = len(items)
    if not n:
        return 0.0, 0.0
    f = full_rate
    q = sum(f * it.full_correct + (1 - f) * it.cheap_correct for it in items) / n
    c = sum(f * it.full_usd + (1 - f) * it.cheap_usd for it in items)
    return q, c


def sweep_length(items: Sequence[RouteItem], thresholds: Iterable[int]) -> list[Strategy]:
    """Evaluate the length heuristic across candidate thresholds (its frontier)."""
    return [evaluate(items, by_length(t), f"len>={t}") for t in thresholds]


def min_cost_at_quality(
    strategies: Iterable[Strategy], target_quality: float
) -> Strategy | None:
    """Cheapest strategy whose quality is at least ``target_quality`` (or None)."""
    eligible = [s for s in strategies if s.quality >= target_quality]
    return min(eligible, key=lambda s: s.cost_usd) if eligible else None


def savings(strategy: Strategy, baseline: Strategy) -> float:
    """Fraction of ``baseline`` cost saved by ``strategy`` (0 if baseline is free)."""
    if baseline.cost_usd == 0:
        return 0.0
    return 1.0 - strategy.cost_usd / baseline.cost_usd


# --- robustness: bootstrap confidence intervals -------------------------------

Statistic = Callable[[Sequence[RouteItem]], float]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolation percentile of an already-sorted list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = k - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bootstrap_ci(
    items: Sequence[RouteItem],
    statistic: Statistic,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Seeded bootstrap CI for ``statistic`` over resampled items (deterministic).

    Resamples the items with replacement ``n_boot`` times, recomputing ``statistic``
    each time, and returns the central ``1 - alpha`` percentile interval. Used to put an
    error bar on single-sample measurements (the n=119 oracle saving, quality gap, …).
    """
    n = len(items)
    if n == 0:
        return 0.0, 0.0
    rng = random.Random(seed)
    stats: list[float] = []
    for _ in range(n_boot):
        sample = [items[rng.randrange(n)] for _ in range(n)]
        stats.append(statistic(sample))
    stats.sort()
    return _percentile(stats, alpha / 2 * 100), _percentile(stats, (1 - alpha / 2) * 100)
