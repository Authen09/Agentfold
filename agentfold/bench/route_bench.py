"""Phase 5 benchmark: the cascade router vs baselines, quality-gated (ROUTER_PROJECT.md §6).

Measure cheap, full, and a verifier-on-cheap ONCE per item, then DERIVE every strategy
from those records so the comparison is consistent and cheap (one live pass):

  * always-cheap / always-full  — trivial baselines
  * oracle                      — perfect per-query tier (the ceiling)
  * naive-heuristic             — route by a cheap feature (length)
  * cascade                     — run cheap, escalate to full only when the verifier is
                                  not confident; cost is NET of the verifier's own tokens

**Done when** the cascade beats always-FULL on cost while holding quality within a fixed
fraction of FULL (default 0.97) and beats the naive heuristic (hard rule #9: every cost is
reported with a quality beside it). A miscalibrated router that under-escalates fails the
quality gate; one that over-escalates fails the cost check.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from agentfold.bench.tasksets import grade_example
from agentfold.route.features import extract_features
from agentfold.route.verifier import Verifier, make_llm_verifier

_SYSTEM = "Answer with only the final answer, as briefly as possible. No explanation."

# A naive router: features -> "cheap" | "full".
Decider = Callable[[dict[str, Any]], str]


@dataclass(frozen=True)
class BenchItem:
    """Per-item measurement from one live pass; all strategies derive from these."""

    id: str
    cheap_correct: bool
    full_correct: bool
    cheap_usd: float
    full_usd: float
    verify_confident: bool
    verify_usd: float
    cheap_s: float = 0.0
    full_s: float = 0.0
    verify_s: float = 0.0
    features: dict[str, Any] = field(default_factory=dict)
    cheap_answer: str = ""  # stored so the artifact stays re-gradeable offline
    full_answer: str = ""


@dataclass
class StrategyResult:
    name: str
    n: int
    n_correct: int
    cost_usd: float
    latency_s: float = 0.0
    n_full: int = 0  # how many queries used the FULL tier

    @property
    def quality(self) -> float:
        return self.n_correct / self.n if self.n else 0.0

    @property
    def mean_cost_usd(self) -> float:
        return self.cost_usd / self.n if self.n else 0.0

    @property
    def full_rate(self) -> float:
        return self.n_full / self.n if self.n else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n": self.n,
            "quality": round(self.quality, 4),
            "cost_usd": round(self.cost_usd, 6),
            "mean_cost_usd": round(self.mean_cost_usd, 6),
            "latency_s": round(self.latency_s, 3),
            "full_rate": round(self.full_rate, 4),
        }


def by_word_count(threshold: int) -> Decider:
    """Naive decider: route to FULL when the query has more than ``threshold`` words."""
    def decide(features: dict[str, Any]) -> str:
        return "full" if int(features.get("word_count", 0)) > threshold else "cheap"
    return decide


# --- derivations (pure) -------------------------------------------------------


def always_cheap(items: list[BenchItem]) -> StrategyResult:
    return StrategyResult("always_cheap", len(items),
                          sum(i.cheap_correct for i in items),
                          sum(i.cheap_usd for i in items),
                          sum(i.cheap_s for i in items), n_full=0)


def always_full(items: list[BenchItem]) -> StrategyResult:
    return StrategyResult("always_full", len(items),
                          sum(i.full_correct for i in items),
                          sum(i.full_usd for i in items),
                          sum(i.full_s for i in items), n_full=len(items))


def oracle(items: list[BenchItem]) -> StrategyResult:
    """Serve the cheapest correct tier; if neither is correct, the cheapest (still wrong)."""
    nc = n_full = 0
    cost = lat = 0.0
    for i in items:
        if i.cheap_correct:
            cost += i.cheap_usd
            lat += i.cheap_s
            nc += 1
        elif i.full_correct:
            cost += i.full_usd
            lat += i.full_s
            nc += 1
            n_full += 1
        else:
            cost += i.cheap_usd
            lat += i.cheap_s
    return StrategyResult("oracle", len(items), nc, cost, lat, n_full)


def naive_heuristic(items: list[BenchItem], decide: Decider) -> StrategyResult:
    nc = n_full = 0
    cost = lat = 0.0
    for i in items:
        if decide(i.features) == "full":
            cost += i.full_usd
            lat += i.full_s
            nc += int(i.full_correct)
            n_full += 1
        else:
            cost += i.cheap_usd
            lat += i.cheap_s
            nc += int(i.cheap_correct)
    return StrategyResult("naive_heuristic", len(items), nc, cost, lat, n_full)


def cascade(items: list[BenchItem]) -> StrategyResult:
    """Run cheap + verifier always; escalate to full only when not confident.

    Cost is NET of overhead: every item pays cheap + verifier, escalated items also pay full.
    """
    nc = n_full = 0
    cost = lat = 0.0
    for i in items:
        cost += i.cheap_usd + i.verify_usd
        lat += i.cheap_s + i.verify_s
        if i.verify_confident:
            nc += int(i.cheap_correct)
        else:
            cost += i.full_usd
            lat += i.full_s
            nc += int(i.full_correct)
            n_full += 1
    return StrategyResult("cascade", len(items), nc, cost, lat, n_full)


def quality_gate(
    router: StrategyResult,
    full: StrategyResult,
    naive: StrategyResult,
    *,
    frac: float = 0.97,
) -> dict[str, Any]:
    """The Phase-5 done condition: router holds quality AND beats full on cost AND beats naive."""
    holds_quality = router.quality >= frac * full.quality
    cheaper_than_full = router.cost_usd < full.cost_usd
    beats_naive = (router.quality, -router.cost_usd) >= (naive.quality, -naive.cost_usd)
    return {
        "frac": frac,
        "quality_floor": round(frac * full.quality, 4),
        "router_quality": round(router.quality, 4),
        "holds_quality": holds_quality,
        "cheaper_than_full": cheaper_than_full,
        "beats_naive": beats_naive,
        "passed": holds_quality and cheaper_than_full and beats_naive,
    }


# --- live measurement (one pass; produces the BenchItems) ---------------------


def measure_bench_items(
    dataset: list[dict[str, Any]],
    *,
    make_client: Callable[[], Any],
    cheap_model: str,
    full_model: str,
    verify_model: str | None = None,
    verifier_factory: Callable[[Any, str], Verifier] = make_llm_verifier,
    example_grader: Callable[[str, dict[str, Any]], bool] = grade_example,
    system: str = _SYSTEM,
) -> list[BenchItem]:
    """Run cheap, full, and verifier-on-cheap for each example; grade; record per-item.

    Three isolated budgeted clients (cheap/full/verify) so each role's spend is separate
    and logged. The verifier runs on the CHEAP answer — that is the cascade's escalation
    signal. Raw answers are stored so the artifact can be re-graded offline later.
    """
    cheap_client, full_client, verify_client = make_client(), make_client(), make_client()
    verifier = verifier_factory(verify_client, verify_model or cheap_model)
    items: list[BenchItem] = []

    def ask(client: Any, model: str, q: str, label: str) -> tuple[str, float, float]:
        before, blat = client.spent_usd, 0.0
        resp = client.call(model=model, system=system,
                           messages=[{"role": "user", "content": q}], label=label)
        return resp.text, client.spent_usd - before, resp.latency_s or blat

    for idx, ex in enumerate(dataset):
        q = str(ex["question"])
        cheap_ans, c_usd, c_s = ask(cheap_client, cheap_model, q, "bench:cheap")
        full_ans, f_usd, f_s = ask(full_client, full_model, q, "bench:full")
        verdict = verifier(q, cheap_ans)
        items.append(BenchItem(
            id=str(ex.get("id", idx)),
            cheap_correct=example_grader(cheap_ans, ex),
            full_correct=example_grader(full_ans, ex),
            cheap_usd=c_usd, full_usd=f_usd, verify_usd=verdict.cost_usd,
            cheap_s=c_s, full_s=f_s,
            verify_confident=verdict.confident,
            features=extract_features(q),
            cheap_answer=cheap_ans, full_answer=full_ans,
        ))
    return items
