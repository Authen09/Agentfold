"""Thin optimizer: find the compilation strategy that maximizes value.

Given a workflow and a golden set, search over *which nodes to compile vs. fall
back* to maximize

    score = alpha * quality - beta * (cost / separate_cost)

where quality is the task metric mean and cost is normalized to the all-separate
(naive multi-agent) baseline, so both terms are ~[0, 1] and alpha/beta are
interpretable. The search is a greedy hill-climb starting from fully-compiled,
flipping the single node whose fallback most improves the score each round.

It is deliberately thin (PROJECT.md Phase 8): capped iterations, and a hard spend
limit — a global ``max_total_usd`` checked between evaluations, plus the budgeted
client's own per-run cap, which raises ``BudgetExceeded`` and stops the search
with the best config found so far. Every evaluation runs through the measured
eval harness; nothing is estimated.

Ship gate (from PROJECT.md): adopt the optimizer only if it beats compile-only on
at least two workflows — check ``result.beats_compile_only`` across your set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentfold.bench.eval import ModeStats, evaluate_run
from agentfold.bench.metrics import Metric
from agentfold.ir import Workflow
from agentfold.llm.pricing import ModelPrice
from agentfold.llm.types import BudgetExceeded


@dataclass
class Candidate:
    fallback_nodes: frozenset[str]
    quality: float
    cost_usd: float
    score: float
    stats: ModeStats


@dataclass
class OptimizeResult:
    best: Candidate
    compile_only: Candidate  # fully compiled (fallback = {})
    separate: Candidate  # all nodes fallback (cost normalizer / naive baseline)
    history: list[Candidate] = field(default_factory=list)
    rounds: int = 0
    stopped_reason: str = "converged"  # converged | max_rounds | budget
    spent_usd: float = 0.0

    @property
    def beats_compile_only(self) -> bool:
        return self.best.score > self.compile_only.score + 1e-12

    def as_dict(self) -> dict[str, Any]:
        return {
            "best_fallback_nodes": sorted(self.best.fallback_nodes),
            "best_quality": round(self.best.quality, 4),
            "best_score": round(self.best.score, 6),
            "compile_only_quality": round(self.compile_only.quality, 4),
            "compile_only_score": round(self.compile_only.score, 6),
            "beats_compile_only": self.beats_compile_only,
            "rounds": self.rounds,
            "evaluations": len(self.history),
            "stopped_reason": self.stopped_reason,
            "spent_usd": round(self.spent_usd, 6),
        }


def optimize(
    workflow: Workflow,
    dataset: list[dict[str, Any]],
    *,
    make_client: Any,
    model: str,
    metric: Metric,
    alpha: float = 1.0,
    beta: float = 1.0,
    max_rounds: int = 4,
    max_total_usd: float | None = None,
    default_model: str = "",
    trials: int = 1,
    prices: dict[str, ModelPrice] | None = None,
) -> OptimizeResult:
    all_nodes = set(workflow.nodes)
    history: list[Candidate] = []
    spent = 0.0

    def within_budget() -> bool:
        return max_total_usd is None or spent < max_total_usd

    def evaluate(fallback: frozenset[str]) -> ModeStats:
        nonlocal spent
        stats = evaluate_run(
            workflow, dataset,
            fallback_nodes=fallback, make_client=make_client, model=model,
            metric=metric, trials=trials, default_model=default_model, prices=prices,
        )
        spent += stats.total_usd
        return stats

    # Baselines: all-separate gives the cost normalizer; all-compiled is the
    # thing we must beat. These always run (the minimum spend).
    sep_stats = evaluate(frozenset(all_nodes))
    norm = sep_stats.total_usd or 1.0

    def score_of(stats: ModeStats) -> float:
        return alpha * stats.metric_mean - beta * (stats.total_usd / norm)

    def candidate(fallback: frozenset[str], stats: ModeStats) -> Candidate:
        return Candidate(fallback, stats.metric_mean, stats.total_usd, score_of(stats), stats)

    separate = candidate(frozenset(all_nodes), sep_stats)
    compile_only = candidate(frozenset(), evaluate(frozenset()))
    history += [separate, compile_only]

    best = compile_only
    current: set[str] = set()
    reason = "converged"
    rounds = 0

    try:
        for r in range(max_rounds):
            if not within_budget():
                reason = "budget"
                break
            rounds = r + 1
            improved: Candidate | None = None
            for node in sorted(all_nodes - current):
                if not within_budget():
                    reason = "budget"
                    break
                cand = candidate(frozenset(current | {node}), evaluate(frozenset(current | {node})))
                history.append(cand)
                if cand.score > best.score + 1e-12 and (
                    improved is None or cand.score > improved.score
                ):
                    improved = cand
            if reason == "budget":
                break
            if improved is None:
                reason = "converged"
                break
            best = improved
            current = set(improved.fallback_nodes)
        else:
            reason = "max_rounds"
    except BudgetExceeded:
        reason = "budget"

    return OptimizeResult(
        best=best,
        compile_only=compile_only,
        separate=separate,
        history=history,
        rounds=rounds,
        stopped_reason=reason,
        spent_usd=spent,
    )
