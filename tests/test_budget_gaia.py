"""GAIA scorer + loader parsing (offline). The official scorer behaviour is locked."""

from __future__ import annotations

from typing import Any

import pytest

from agentfold.budget import gaia

# --- official scorer ----------------------------------------------------------


def test_scorer_numeric() -> None:
    assert gaia.question_scorer("17", "17") is True
    assert gaia.question_scorer("17.0", "17") is True
    assert gaia.question_scorer("$17", "17") is True
    assert gaia.question_scorer("17,000", "17000") is True
    assert gaia.question_scorer("the answer is 17", "17") is False  # not a clean number
    assert gaia.question_scorer("18", "17") is False


def test_scorer_string_quasi_exact() -> None:
    assert gaia.question_scorer("Paris", "paris") is True
    assert gaia.question_scorer("  Paris.  ", "Paris") is True  # space/punct-insensitive
    assert gaia.question_scorer("New York City", "new york city") is True
    assert gaia.question_scorer("London", "Paris") is False


def test_scorer_comma_list() -> None:
    assert gaia.question_scorer("apple, banana", "apple,banana") is True
    assert gaia.question_scorer("1, 2, 3", "1,2,3") is True  # numeric elems normalized
    assert gaia.question_scorer("apple, banana", "apple,banana,cherry") is False  # length
    assert gaia.question_scorer("apple, cherry", "apple,banana") is False


def test_scorer_none_answer() -> None:
    assert gaia.question_scorer(None, "17") is False  # type: ignore[arg-type]
    assert gaia.question_scorer("", "17") is False


# --- loader parsing (pure, no network) ----------------------------------------


def _records() -> list[dict[str, Any]]:
    return [
        {"task_id": "t1", "Question": "Q1?", "Level": 1, "Final answer": "17",
         "file_name": "", "file_path": ""},
        {"task_id": "t2", "Question": "Q2?", "Level": 1, "Final answer": "paris",
         "file_name": "data.xlsx", "file_path": "2023/validation/data.xlsx"},
    ]


def test_records_to_tasks_all() -> None:
    tasks = gaia._records_to_tasks(_records(), only_text=False)
    assert len(tasks) == 2
    t1, t2 = tasks
    assert t1.task_id == "t1" and t1.question == "Q1?" and t1.answer == "17"
    assert t1.level == 1 and t1.has_file is False
    assert t2.has_file is True and t2.file_name == "data.xlsx"


def test_records_to_tasks_only_text_filters_attachments() -> None:
    tasks = gaia._records_to_tasks(_records(), only_text=True)
    assert [t.task_id for t in tasks] == ["t1"]  # the xlsx task is dropped


def test_gaia_task_score() -> None:
    t = gaia.GaiaTask("t", "q", "17", 1)
    assert t.score("17.0") is True
    assert t.score("18") is False


# --- live: real gated GAIA load (skipped unless --live; needs HF_TOKEN) --------


@pytest.mark.live
def test_load_real_gaia_level1_validation() -> None:
    import os
    import pathlib

    if not os.environ.get("HF_TOKEN"):
        env = pathlib.Path(__file__).resolve().parent.parent / ".env"
        for line in env.read_text().splitlines():
            if line.startswith("HF_TOKEN="):
                os.environ["HF_TOKEN"] = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
    tasks = gaia.load_gaia_level(1, split="validation", only_text=True)
    assert tasks, "no tasks loaded"
    assert all(t.level == 1 and not t.has_file for t in tasks)
    assert all(t.question and t.answer for t in tasks)
