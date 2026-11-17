"""Router Phase 2: tiers + fixed-tier policy + features (FakeLLM, offline).

Acceptance (ROUTER_PROJECT.md Phase 2): each tier runs end to end; a fixed-tier policy
routes every query to that tier; the decision/tier cost is logged and attributable.
"""
from __future__ import annotations

import json
from pathlib import Path

from agentfold.llm.client import BudgetedClient
from agentfold.llm.fake import FakeLLM
from agentfold.route import features as F
from agentfold.route import tiers as T
from agentfold.route.policy import FixedTierPolicy, RouteDecision, RoutePolicy


def _client(tmp_path: Path) -> BudgetedClient:
    return BudgetedClient(FakeLLM(), max_usd=10.0, log_path=tmp_path / "r.jsonl")


def _tiers(client: BudgetedClient) -> list[T.RouteTier]:
    return [
        T.make_llm_tier("cheap", 0, client=client, model="claude-haiku-5-5"),
        T.make_llm_tier("full", 1, client=client, model="claude-sonnet-5-5"),
    ]


# --- tiers --------------------------------------------------------------------


def test_tier_runs_end_to_end(tmp_path: Path) -> None:
    client = _client(tmp_path)
    cheap, _ = _tiers(client)
    answer = cheap.run("2+2?")
    assert "claude-haiku-5-5" in answer  # the cheap model actually ran
    assert client.n_calls == 1 and client.spent_usd > 0


def test_tiers_are_ranked(tmp_path: Path) -> None:
    cheap, full = _tiers(_client(tmp_path))
    assert cheap.rank == 0 and full.rank == 1


# --- features (no LLM) --------------------------------------------------------


def test_features_extracted() -> None:
    f = F.extract_features("Calculate 2 + 2 = ?")
    assert {"char_len", "word_count", "has_question_mark", "n_numbers",
            "has_math_keyword"} <= set(f)
    assert f["has_question_mark"] is True
    assert f["n_numbers"] >= 2
    assert f["has_math_keyword"] is True
    g = F.extract_features("hello world")
    assert g["has_question_mark"] is False and g["has_math_keyword"] is False
    assert g["word_count"] == 2


# --- policy -------------------------------------------------------------------


def test_fixed_tier_policy_routes_all_to_target(tmp_path: Path) -> None:
    policy = FixedTierPolicy(_tiers(_client(tmp_path)), target="full")
    for q in ["hi", "what is 2+2?", "a much longer multi-step reasoning query here"]:
        d = policy.decide(q, F.extract_features(q))
        assert isinstance(d, RouteDecision) and d.tier == "full"


def test_default_policy_picks_lowest_rank(tmp_path: Path) -> None:
    policy = RoutePolicy(_tiers(_client(tmp_path)))
    assert policy.decide("q", F.extract_features("q")).tier == "cheap"


def test_route_end_to_end_returns_decision_and_answer(tmp_path: Path) -> None:
    policy = FixedTierPolicy(_tiers(_client(tmp_path)), target="cheap")
    res = policy.route("2+2?")
    assert res.decision.tier == "cheap"
    assert "claude-haiku-5-5" in res.answer


def test_decision_cost_is_attributable(tmp_path: Path) -> None:
    # A feature-based decision spends NO tokens; the only logged call is the tier's,
    # and it carries an attributable label (hard rule #2/#9).
    client = _client(tmp_path)
    policy = FixedTierPolicy(_tiers(client), target="cheap")
    policy.route("2+2?")
    assert client.n_calls == 1  # decision added no LLM call
    lines = [json.loads(ln) for ln in (tmp_path / "r.jsonl").read_text().splitlines()]
    assert len(lines) == 1
    assert lines[0]["label"] == "route:cheap"  # attributable to the tier that ran
