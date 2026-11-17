"""Route tiers: compute paths a query can be sent down (ROUTER_PROJECT.md §5).

A ``RouteTier`` pairs a name and a rank (0 = cheapest) with a ``run(query) -> answer``
callable. ``make_llm_tier`` builds a tier that answers via an existing
``BudgetedClient`` at a chosen model — the same call pattern the Phase 0/1 survey used,
so tiers REUSE agentfold's LLM layer rather than fork it (hard rule #1). Every tier call
is therefore budgeted and logged, with an attributable per-tier label (hard rule #2).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Match the survey's prompt so a tier's answers are comparable to the headroom data.
DEFAULT_SYSTEM = "Answer with only the final answer, as briefly as possible. No explanation."


@dataclass(frozen=True)
class RouteTier:
    name: str  # "cheap" | "mid" | "full"
    run: Callable[[str], Any]  # takes a query, returns an answer
    rank: int  # 0 = cheapest; higher = more compute


def make_llm_tier(
    name: str,
    rank: int,
    *,
    client: Any,
    model: str,
    system: str = DEFAULT_SYSTEM,
    label: str | None = None,
) -> RouteTier:
    """Build a tier that answers ``query`` with one budgeted call to ``model``.

    ``client`` is a ``BudgetedClient`` (or any object with the same ``call`` signature);
    the call is logged under ``label`` (default ``route:<name>``) so this tier's spend is
    attributable in ``runs/*.jsonl``.
    """
    lbl = label or f"route:{name}"

    def run(query: str) -> Any:
        resp = client.call(
            model=model, system=system,
            messages=[{"role": "user", "content": query}],
            label=lbl,
        )
        return resp.text

    return RouteTier(name=name, run=run, rank=rank)
