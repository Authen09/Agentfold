"""Shared task-set substrate: adapters, grading, seeded sampling (offline)."""

from __future__ import annotations

from typing import Any

import pytest

from agentfold.bench import tasksets as ts
from agentfold.bench.route_survey import run_survey
from agentfold.llm.client import BudgetedClient
from agentfold.llm.types import LLMResponse, Usage

# --- adapters (fixture rows mirror each benchmark's real schema) -------------


def test_adapt_mmlu_pro() -> None:
    row = {
        "question_id": 7,
        "question": "What is 1+1?",
        "options": ["one", "two", "three", "four"],
        "answer": "B",
    }
    t = ts.adapt_mmlu_pro(row)
    assert t.kind == "mc" and t.source == "mmlu_pro" and t.answer == "B"
    assert t.choices == ("one", "two", "three", "four")
    assert "A) one" in t.question and "B) two" in t.question
    assert ts._MC_INSTRUCTION in t.question
    assert t.id == "mmlu_pro:7"


def test_adapt_gsm8k_extracts_final_number() -> None:
    row = {"question": "Compute it.", "answer": "long reasoning here\n#### 1,024"}
    t = ts.adapt_gsm8k(row, idx=3)
    assert t.kind == "numeric" and t.source == "gsm8k" and t.answer == "1024"
    assert "final number" in t.question.lower()
    assert t.id == "gsm8k:3"


def test_adapt_bbh_multiple_choice_and_text_and_numeric() -> None:
    mc = ts.adapt_bbh({"input": "Pick one. (A) x (B) y", "target": "(A)"}, 0, "logic")
    assert mc.kind == "mc" and mc.answer == "A" and mc.source == "bbh"

    txt = ts.adapt_bbh({"input": "Valid?", "target": "Yes"}, 1, "logic")
    assert txt.kind == "text" and txt.answer == "Yes"

    num = ts.adapt_bbh({"input": "How many?", "target": "42"}, 2, "count")
    assert num.kind == "numeric" and num.answer == "42"


# --- letter extraction / grading --------------------------------------------


def test_extract_letter_forms() -> None:
    assert ts.extract_letter("C") == "C"
    assert ts.extract_letter("(C)") == "C"
    assert ts.extract_letter("Answer: C") == "C"
    assert ts.extract_letter("The answer is C.") == "C"  # not the 'T' in 'The'
    assert ts.extract_letter("c") == "C"


def test_extract_letter_respects_range() -> None:
    assert ts.extract_letter("E", 4) is None  # options only A-D
    assert ts.extract_letter("D", 4) == "D"
    assert ts.extract_letter("K", 10) is None  # MMLU-Pro is A-J
    # Range now spans A-Z when the option count is unknown (BBH has options past J).
    assert ts.extract_letter("Z", 0) == "Z"
    assert ts.extract_letter("P", 18) == "P"  # BBH colored-objects, ref past J
    assert ts.extract_letter("no letter here!") is None


def test_extract_letter_prefers_final_answer() -> None:
    # the "C" in "C-14" must not beat the real final answer
    assert ts.extract_letter("Using C-14 decay, the answer is E", 9) == "E"
    # a letter mentioned while reasoning loses to the declared choice
    assert ts.extract_letter("(A) is wrong; the answer is (B)", 4) == "B"
    assert ts.extract_letter("between B and D, I pick D", 4) == "D"
    # "answer is OPTION A" must capture A, not the O in OPTION
    assert ts.extract_letter("the answer is option A", 10) == "A"


def test_extract_final_number() -> None:
    assert ts.extract_final_number("The answer is 40.") == 40.0
    assert ts.extract_final_number("40 items at $3 = 120") == 120.0  # final, not 40
    assert ts.extract_final_number("answer: 3.5") == 3.5
    assert ts.extract_final_number("about 1,024") == 1024.0
    assert ts.extract_final_number("no numbers here") is None


def test_grade_example_mc() -> None:
    ex: dict[str, Any] = {"kind": "mc", "answer": "C", "choices": ["a", "b", "c", "d"]}
    assert ts.grade_example("C", ex) is True
    assert ts.grade_example("The answer is C.", ex) is True
    assert ts.grade_example("B", ex) is False
    assert ts.grade_example("(C) because ...", ex) is True


def test_grade_example_numeric_and_text() -> None:
    assert ts.grade_example("1024", {"kind": "numeric", "answer": "1024"}) is True
    assert ts.grade_example("it is 1024.", {"kind": "numeric", "answer": "1024"}) is True
    assert ts.grade_example("512", {"kind": "numeric", "answer": "1024"}) is False
    assert ts.grade_example("Yes, valid", {"kind": "text", "answer": "yes"}) is True


def test_grade_example_numeric_no_false_positive_on_midcalc() -> None:
    # final answer is 120; the reference 40 appears mid-reasoning but is NOT the answer
    ex = {"kind": "numeric", "answer": "40"}
    assert ts.grade_example("40 items at $3 each = 120", ex) is False
    # and the converse: the real final answer is graded right
    right = {"kind": "numeric", "answer": "120"}
    assert ts.grade_example("40 items at $3 each = 120", right) is True


def test_grade_example_text_whole_word() -> None:
    assert ts.grade_example("invalid", {"kind": "text", "answer": "valid"}) is False
    assert ts.grade_example("This argument is valid.", {"kind": "text", "answer": "valid"}) is True


def test_grade_example_mc_bbh_range_from_question() -> None:
    # BBH carries options inline and choices is empty; the range is derived from labels
    q = "Options:\n(A) a (B) b (C) c (D) d (E) e (F) f (P) p (Q) q (R) r\n\nletter?"
    ex = {"kind": "mc", "answer": "R", "choices": [], "question": q}
    assert ts.grade_example("R", ex) is True  # past J, now extractable
    assert ts.grade_example("The answer is R.", ex) is True
    assert ts.grade_example("Q", ex) is False  # wrong letter, still in range


def test_grade_task_wrapper() -> None:
    t = ts.Task("x", "q?", "A", "mc", "bbh", choices=("a", "b"))
    assert ts.grade(t, "A") is True
    assert ts.grade(t, "B") is False


# --- seeded sampling (offline, no network) ----------------------------------


def _rows(n: int) -> list[dict[str, Any]]:
    return [
        {"question_id": i, "question": f"q{i}", "options": ["a", "b", "c", "d"], "answer": "A"}
        for i in range(n)
    ]


def test_sample_and_adapt_is_deterministic_and_bounded() -> None:
    rows = _rows(50)
    a = ts.sample_and_adapt(rows, ts.adapt_mmlu_pro, 10, seed=1)
    b = ts.sample_and_adapt(rows, ts.adapt_mmlu_pro, 10, seed=1)
    c = ts.sample_and_adapt(rows, ts.adapt_mmlu_pro, 10, seed=2)
    assert len(a) == 10
    assert [t.id for t in a] == [t.id for t in b]  # same seed -> same picks
    assert [t.id for t in a] != [t.id for t in c]  # different seed -> different picks
    # n exceeding row count returns all rows
    assert len(ts.sample_and_adapt(rows, ts.adapt_mmlu_pro, 999, seed=1)) == 50


def test_load_source_offline_via_monkeypatched_loader(monkeypatch: Any) -> None:
    monkeypatch.setattr(ts, "_load_rows", lambda *a, **k: _rows(30))
    out = ts.load_source("mmlu_pro", 5, seed=0)
    assert len(out) == 5 and all(t.source == "mmlu_pro" for t in out)


def test_load_source_unknown_raises() -> None:
    with pytest.raises(ValueError, match="unknown source"):
        ts.load_source("nope", 1)


def test_default_mix_and_dataset_shape() -> None:
    assert sum(ts.DEFAULT_MIX.values()) == 50
    ds = ts.tasks_to_dataset([ts.Task("a", "q", "A", "mc", "bbh", ("x", "y"))])
    assert ds[0]["kind"] == "mc" and ds[0]["question"] == "q"
    # run_survey consumes {"question", "answer"}; both present
    assert {"question", "answer", "id"} <= set(ds[0])


# --- live schema check (skipped unless --live) ------------------------------


# --- run_survey + example_grader dispatch (offline, scripted provider) -------


class _Script:
    def __init__(self, table: dict[tuple[str, str], str]) -> None:
        self.table = table

    def complete(self, *, model: str, system: str, messages: Any, cache: bool = False) -> Any:
        q = messages[-1]["content"]
        return LLMResponse(
            text=self.table.get((model, q), ""),
            model=model,
            usage=Usage(input_tokens=10, output_tokens=2),
        )


def test_run_survey_with_example_grader_dispatches_by_kind(tmp_path: Any) -> None:
    cheap, full = "claude-haiku-5-5", "claude-sonnet-5-5"  # priced models
    mc = ts.Task("mmlu_pro:1", "Pick.\nA) x\nB) y\n\nletter?", "B", "mc", "mmlu_pro", ("x", "y"))
    num = ts.Task("gsm8k:1", "2+2?\n\nfinal number.", "4", "numeric", "gsm8k")
    ds = ts.tasks_to_dataset([mc, num])
    qmc, qnum = ds[0]["question"], ds[1]["question"]
    script = _Script(
        {
            (cheap, qmc): "A",  # mc WRONG
            (cheap, qnum): "4",  # numeric right
            (full, qmc): "B",  # mc right
            (full, qnum): "4",  # numeric right
        }
    )
    counter = {"i": 0}

    def mk() -> BudgetedClient:
        counter["i"] += 1
        return BudgetedClient(script, max_usd=1e9, log_path=tmp_path / f"s{counter['i']}.jsonl")

    res = run_survey(
        ds, make_client=mk, cheap_model=cheap, full_model=full, example_grader=ts.grade_example
    )
    assert res.n == 2
    assert res.cheap_quality == 0.5  # numeric right, mc wrong
    assert res.full_quality == 1.0
    assert res.needs_full == 0.5  # the mc item: full right, cheap wrong
    assert res.headroom == 0.5


# --- live schema check (skipped unless --live) ------------------------------


@pytest.mark.live
def test_live_sources_load_real_schema() -> None:
    for name in ("gsm8k", "bbh", "mmlu_pro"):
        tasks = ts.load_source(name, 2, seed=0)
        assert tasks and all(t.question and t.answer for t in tasks)
