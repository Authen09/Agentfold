"""Shared task-set substrate: adapters, grading, seeded sampling (offline)."""

from __future__ import annotations

from typing import Any

import pytest

from agentfold.bench import tasksets as ts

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
    assert ts.extract_letter("Z", 0) is None  # Z beyond A-J even when unbounded
    assert ts.extract_letter("no letter here!") is None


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


@pytest.mark.live
def test_live_sources_load_real_schema() -> None:
    for name in ("gsm8k", "bbh", "mmlu_pro"):
        tasks = ts.load_source(name, 2, seed=0)
        assert tasks and all(t.question and t.answer for t in tasks)
