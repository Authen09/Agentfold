"""Phase 0 headroom survey: grader + survey aggregation (offline, scripted)."""

from __future__ import annotations

from agentfold.bench.route_survey import (
    ItemResult,
    SurveyResult,
    normalize,
    qa_correct,
    run_survey,
)
from agentfold.llm.client import BudgetedClient
from agentfold.llm.types import LLMResponse, Usage

_CHEAP = "claude-haiku-5-5"
_FULL = "claude-sonnet-5-5"


# --- grader -----------------------------------------------------------------


def test_qa_correct_text_and_numeric() -> None:
    assert qa_correct("Paris", "Paris") is True
    assert qa_correct("The capital is Paris.", "Paris") is True
    assert qa_correct("London", "Paris") is False
    assert qa_correct("40 km/h", "40") is True  # number token extracted from text
    assert qa_correct("The answer is 17.", "17") is True
    assert qa_correct("7", "17") is False  # 7 is not the token 17
    assert qa_correct("170", "17") is False  # no substring false-positive on numbers
    assert qa_correct("", "4") is False
    assert qa_correct("about 1,024", "1024") is True  # commas stripped


def test_normalize() -> None:
    assert normalize("  The  CAPITAL, is Paris! ") == "the capital is paris"


# --- survey aggregation with a scripted provider ----------------------------


class _Script:
    """Returns a fixed answer per (model, question); lets the test fix correctness."""

    def __init__(self, table: dict) -> None:
        self.table = table

    def complete(self, *, model, system, messages, cache=False):
        q = messages[-1]["content"]
        text = self.table.get((model, q), "")
        return LLMResponse(text=text, model=model, usage=Usage(input_tokens=20, output_tokens=5))


def _dataset():
    return [
        {"id": "q1", "question": "Q1", "answer": "A"},  # cheap right, full right
        {"id": "q2", "question": "Q2", "answer": "B"},  # cheap wrong, full right  -> needs full
        {"id": "q3", "question": "Q3", "answer": "C"},  # cheap right, full right
        {"id": "q4", "question": "Q4", "answer": "D"},  # cheap wrong, full wrong
    ]


def _factory(tmp_path):
    script = _Script({
        (_CHEAP, "Q1"): "A", (_CHEAP, "Q2"): "X", (_CHEAP, "Q3"): "C", (_CHEAP, "Q4"): "X",
        (_FULL, "Q1"): "A", (_FULL, "Q2"): "B", (_FULL, "Q3"): "C", (_FULL, "Q4"): "Y",
    })
    n = {"i": 0}

    def make():
        n["i"] += 1
        return BudgetedClient(script, max_usd=1e9, log_path=tmp_path / f"s{n['i']}.jsonl")

    return make


def _survey(tmp_path) -> SurveyResult:
    return run_survey(
        _dataset(), make_client=_factory(tmp_path), cheap_model=_CHEAP, full_model=_FULL
    )


def test_survey_headroom_and_quality(tmp_path) -> None:
    res = _survey(tmp_path)
    assert res.n == 4
    assert res.cheap_quality == 0.5  # q1, q3
    assert res.full_quality == 0.75  # q1, q2, q3
    # headroom = cheap loses nothing: q1 (both right), q3 (both right), q4 (both wrong)
    assert res.headroom == 0.75
    assert res.needs_full == 0.25  # only q2: full right, cheap wrong
    assert res.headroom + res.needs_full == 1.0


def test_survey_measures_cost_per_tier(tmp_path) -> None:
    res = _survey(tmp_path)
    assert res.cheap_usd > 0 and res.full_usd > 0
    # same tokens, Sonnet priced higher than Haiku -> FULL costs more per query.
    assert res.full_usd > res.cheap_usd
    assert res.cost_ratio > 1.0


def test_survey_result_as_dict_jsonable(tmp_path) -> None:
    res = _survey(tmp_path)
    d = res.as_dict()
    assert d["headroom"] == 0.75 and d["n"] == 4


def test_item_result_flags() -> None:
    needs = ItemResult("x", cheap_correct=False, full_correct=True)
    assert needs.needs_full is True and needs.cheap_matches_full is False
    both_wrong = ItemResult("y", cheap_correct=False, full_correct=False)
    assert both_wrong.needs_full is False and both_wrong.cheap_matches_full is True


def test_real_qa_dataset_loads_and_is_shaped() -> None:
    from agentfold.bench.metrics import load_dataset

    rows = load_dataset("docs/route_qa.jsonl")
    assert len(rows) >= 20
    assert all({"id", "question", "answer"} <= set(r) for r in rows)
    assert isinstance(SurveyResult(_CHEAP, _FULL).headroom, float)  # empty survey -> 0.0
