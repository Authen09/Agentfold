"""GAIA task loading + the official GAIA scorer (budget spike eval substrate).

We adopt the gated ``gaia-benchmark/GAIA`` dataset (board: adopt an external GAIA-style
harness, don't hand-build). Questions + gold answers live in parquet under
``2023/<split>/metadata.level<N>.parquet``; the validation split has answers (test is
leaderboard-only), so the headroom survey scores on validation.

``question_scorer`` is a faithful port of GAIA's official scorer (number / string /
comma-list quasi-exact match) so our Acc@B uses the same grading as the benchmark — no
bespoke grader, no LLM judge (deterministic, reproducible).

Downloading needs ``HF_TOKEN`` in the environment (read by the caller from ``.env``) and
the dataset's terms accepted; the token is passed to ``huggingface_hub`` and never logged.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass
from typing import Any

# --- official GAIA scorer (ported) -------------------------------------------


def _is_float(element: Any) -> bool:
    try:
        float(element)
        return True
    except (ValueError, TypeError):
        return False


def normalize_number_str(number_str: str) -> float:
    """Strip $,%, separators and parse; unparseable -> inf (so it fails a number match)."""
    for ch in ["$", "%", ","]:
        number_str = number_str.replace(ch, "")
    try:
        return float(number_str)
    except ValueError:
        return float("inf")


def split_string(s: str, char_list: tuple[str, ...] = (",", ";")) -> list[str]:
    pattern = f"[{''.join(char_list)}]"
    return re.split(pattern, s)


def normalize_str(input_str: str, *, remove_punct: bool = True) -> str:
    """GAIA string normalization: drop all whitespace, lowercase, optional punctuation."""
    no_spaces = re.sub(r"\s", "", input_str)
    if remove_punct:
        translator = str.maketrans("", "", string.punctuation)
        return no_spaces.lower().translate(translator)
    return no_spaces.lower()


def question_scorer(model_answer: str, ground_truth: str) -> bool:
    """Faithful GAIA scorer: numeric / comma-list / string quasi-exact match."""
    model_answer = "" if model_answer is None else str(model_answer)
    if _is_float(ground_truth):
        return normalize_number_str(model_answer) == float(ground_truth)
    if any(c in ground_truth for c in [",", ";"]):
        gt_elems = split_string(ground_truth)
        ma_elems = split_string(model_answer)
        if len(gt_elems) != len(ma_elems):
            return False
        comparisons = []
        for ma_elem, gt_elem in zip(ma_elems, gt_elems, strict=True):
            if _is_float(gt_elem):
                comparisons.append(normalize_number_str(ma_elem) == float(gt_elem))
            else:
                comparisons.append(
                    normalize_str(ma_elem, remove_punct=False)
                    == normalize_str(gt_elem, remove_punct=False)
                )
        return all(comparisons)
    return normalize_str(model_answer) == normalize_str(ground_truth)


# --- task model + loading -----------------------------------------------------


@dataclass(frozen=True)
class GaiaTask:
    task_id: str
    question: str
    answer: str
    level: int
    file_name: str = ""
    file_path: str = ""

    @property
    def has_file(self) -> bool:
        return bool(self.file_name.strip())

    def score(self, model_answer: str) -> bool:
        return question_scorer(model_answer, self.answer)


def _records_to_tasks(records: list[dict[str, Any]], *, only_text: bool) -> list[GaiaTask]:
    """Pure: parquet rows -> GaiaTask list, optionally keeping only no-attachment tasks."""
    tasks: list[GaiaTask] = []
    for r in records:
        file_name = str(r.get("file_name") or "").strip()
        if only_text and file_name:
            continue
        tasks.append(
            GaiaTask(
                task_id=str(r["task_id"]),
                question=str(r["Question"]),
                answer=str(r["Final answer"]),
                level=int(r.get("Level", 0) or 0),
                file_name=file_name,
                file_path=str(r.get("file_path") or "").strip(),
            )
        )
    return tasks


def load_gaia_level(
    level: int,
    *,
    split: str = "validation",
    only_text: bool = False,
    token: str | None = None,
) -> list[GaiaTask]:
    """Load GAIA tasks for one level/split from the gated HF parquet.

    Lazy imports so this module (and the test suite) need neither huggingface_hub nor
    pandas unless a real load happens. ``token`` defaults to the ``HF_TOKEN`` env var.
    """
    import pandas as pd  # lazy
    from huggingface_hub import hf_hub_download  # lazy

    path = hf_hub_download(
        "gaia-benchmark/GAIA",
        f"2023/{split}/metadata.level{level}.parquet",
        repo_type="dataset",
        token=token,
    )
    records = pd.read_parquet(path).to_dict("records")
    return _records_to_tasks(records, only_text=only_text)
