"""Phase 8: scored verifier + threshold calibration (offline)."""
from __future__ import annotations

from pathlib import Path

from agentfold.llm.client import BudgetedClient
from agentfold.llm.types import LLMResponse, Usage
from agentfold.route import verifier as V
from agentfold.route.calibrate import ScoredItem, calibrate_threshold, cascade_at_threshold


class _Script:
    def __init__(self, text: str) -> None:
        self.text = text

    def complete(self, *, model: str, system: str | None, messages: object,
                 cache: bool = False, stop_sequences: object = None) -> LLMResponse:
        return LLMResponse(text=self.text, model=model,
                           usage=Usage(input_tokens=20, output_tokens=1))


# --- scored verifier ----------------------------------------------------------


def test_scored_verifier_parses_score_and_thresholds(tmp_path: Path) -> None:
    hi = BudgetedClient(_Script("85"), max_usd=1.0, log_path=tmp_path / "a.jsonl")
    v = V.make_scored_verifier(hi, "claude-haiku-5-5", threshold=50.0)("q", "ans")
    assert v.score == 85.0 and v.confident is True and v.cost_usd > 0

    lo = BudgetedClient(_Script("I'd say about 20 out of 100"), max_usd=1.0,
                        log_path=tmp_path / "b.jsonl")
    v2 = V.make_scored_verifier(lo, "claude-haiku-5-5", threshold=50.0)("q", "ans")
    assert v2.score == 20.0 and v2.confident is False

    none = BudgetedClient(_Script("no idea"), max_usd=1.0, log_path=tmp_path / "c.jsonl")
    assert V.make_scored_verifier(none, "claude-haiku-5-5")("q", "ans").score == 0.0


# --- calibration (pure) -------------------------------------------------------


def _items() -> list[ScoredItem]:
    # high score -> cheap already right; low score -> needs full. cheap=$1, full=$10.
    return [
        ScoredItem("A", 90, True, True, 1.0, 10.0),
        ScoredItem("B", 80, True, True, 1.0, 10.0),
        ScoredItem("C", 20, False, True, 1.0, 10.0),
        ScoredItem("D", 10, False, True, 1.0, 10.0),
    ]


def test_cascade_at_threshold_extremes() -> None:
    items = _items()
    all_cheap = cascade_at_threshold(items, 0.0)  # score>=0 always -> never escalate
    assert all_cheap.n_full == 0 and all_cheap.cost_usd == 4.0 and all_cheap.quality == 0.5
    all_full = cascade_at_threshold(items, 101.0)  # score<101 always -> always escalate
    assert all_full.n_full == 4 and all_full.cost_usd == 4.0 + 40.0 and all_full.quality == 1.0


def test_calibrate_finds_cheapest_threshold_holding_quality() -> None:
    items = _items()
    # FULL quality here is 1.0 (every item's full answer is right).
    t = calibrate_threshold(items, full_quality=1.0, frac=0.97)
    r = cascade_at_threshold(items, t)
    assert r.quality >= 0.97  # holds the gate
    assert r.n_full == 2  # escalates only C,D (the ones that need it), not A,B
    assert r.cost_usd < cascade_at_threshold(items, 101.0).cost_usd  # cheaper than always-full


def test_calibrate_falls_back_when_quality_unreachable() -> None:
    # If cheap is never right and the floor is 1.0, only always-escalate meets it.
    items = [ScoredItem("x", 95, False, True, 1.0, 10.0)]
    t = calibrate_threshold(items, full_quality=1.0, frac=1.0)
    r = cascade_at_threshold(items, t)
    assert r.quality == 1.0 and r.n_full == 1
