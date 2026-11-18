"""Phase 8: recalibrate the cascade's escalation threshold from logged outcomes.

The Phase-5 cascade used a binary YES/NO verifier and over-escalated (58% to FULL vs the
oracle's 21%). With a GRADED verifier (0-100 confidence, ``make_scored_verifier``) we can
log, per query, the confidence score alongside whether cheap/full were actually right, then
pick the escalation threshold that MINIMIZES cost while holding quality at the gate. This is
the closed-loop step (ROUTER_PROJECT.md Phase 8): learn the threshold from data, don't guess.

All functions here are pure; the live scoring pass that produces ``ScoredItem``s is a thin
script that reuses the Phase-5 records (stored cheap/full correctness) plus one cheap scoring
call per item. Calibrate on a TRAIN split and report on a held-out TEST split (honest at n~119).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScoredItem:
    id: str
    score: float  # 0-100 verifier confidence in the CHEAP answer
    cheap_correct: bool
    full_correct: bool
    cheap_usd: float
    full_usd: float
    verify_usd: float = 0.0


@dataclass
class CalibResult:
    threshold: float
    n: int
    n_correct: int
    cost_usd: float
    n_full: int

    @property
    def quality(self) -> float:
        return self.n_correct / self.n if self.n else 0.0

    @property
    def full_rate(self) -> float:
        return self.n_full / self.n if self.n else 0.0


def cascade_at_threshold(items: list[ScoredItem], threshold: float) -> CalibResult:
    """Escalate to FULL when the verifier's confidence score is BELOW ``threshold``.

    Every item pays cheap + verifier; escalated items also pay full (cost is net of overhead).
    threshold=0 never escalates (all cheap); threshold>100 always escalates (all full).
    """
    nc = n_full = 0
    cost = 0.0
    for i in items:
        cost += i.cheap_usd + i.verify_usd
        if i.score >= threshold:
            nc += int(i.cheap_correct)
        else:
            cost += i.full_usd
            nc += int(i.full_correct)
            n_full += 1
    return CalibResult(threshold, len(items), nc, cost, n_full)


def calibrate_threshold(
    items: list[ScoredItem], *, full_quality: float, frac: float = 0.97
) -> float:
    """Pick the cheapest escalation threshold whose quality holds >= ``frac`` x FULL quality.

    Sweeps the observed scores as candidate thresholds. Since raising the threshold escalates
    more (more cost, >= quality), the min-cost threshold meeting the floor is returned; if none
    meets it, returns 101.0 (always escalate = FULL quality, the safe fallback).
    """
    floor = frac * full_quality
    candidates = sorted({i.score for i in items} | {0.0, 101.0})
    best_t: float | None = None
    best_cost = float("inf")
    for t in candidates:
        r = cascade_at_threshold(items, t)
        if r.quality >= floor and r.cost_usd < best_cost:
            best_t, best_cost = t, r.cost_usd
    return best_t if best_t is not None else 101.0
