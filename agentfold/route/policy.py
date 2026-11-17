"""Route policies: decide which tier serves a query (ROUTER_PROJECT.md §5).

``RoutePolicy`` holds the tiers and a ``decide(query, features) -> RouteDecision``; the
base policy routes to the cheapest tier, and ``FixedTierPolicy`` pins every query to one
named tier (the Phase 2 control). ``route()`` is the end-to-end convenience: extract
features (if not supplied), decide, run the chosen tier. A decision may itself spend
tokens in later phases (a classifier); here the decision is feature-only and free, so a
routed query's only logged LLM cost is the tier it runs (attributable per hard rule #2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agentfold.route.features import extract_features
from agentfold.route.tiers import RouteTier


@dataclass
class RouteDecision:
    tier: str
    reason: str  # why this tier (feature / classifier / escalation)
    escalated_from: str | None = None


@dataclass
class RouteResult:
    decision: RouteDecision
    answer: Any


@dataclass
class RoutePolicy:
    tiers: list[RouteTier]

    def _by_name(self) -> dict[str, RouteTier]:
        return {t.name: t for t in self.tiers}

    def decide(self, query: str, features: dict[str, Any]) -> RouteDecision:
        """Default: route to the cheapest (lowest-rank) tier."""
        cheapest = min(self.tiers, key=lambda t: t.rank)
        return RouteDecision(tier=cheapest.name, reason="default:lowest-rank")

    def route(self, query: str, *, features: dict[str, Any] | None = None) -> RouteResult:
        feats = features if features is not None else extract_features(query)
        decision = self.decide(query, feats)
        tiers = self._by_name()
        if decision.tier not in tiers:
            raise KeyError(f"decided tier {decision.tier!r} is not among {sorted(tiers)}")
        return RouteResult(decision=decision, answer=tiers[decision.tier].run(query))


@dataclass
class FixedTierPolicy(RoutePolicy):
    """Control policy: send every query to ``target`` regardless of the query."""

    target: str = "cheap"

    def decide(self, query: str, features: dict[str, Any]) -> RouteDecision:
        return RouteDecision(tier=self.target, reason=f"fixed:{self.target}")
