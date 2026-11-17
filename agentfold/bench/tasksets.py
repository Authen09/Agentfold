"""Shared graded task-set substrate for the router and budget harnesses.

Both companion efforts (``agentfold-route`` and the deferred ``agentfold-budget``
spike) were blocked on the same missing piece: a *tier-discriminating* graded task
set — one where a cheap model genuinely fails a measurable fraction that a full model
recovers. A toy trivia/arithmetic set does not discriminate modern models (the Phase 0
survey came back headroom=1.00, needs_full=0.00). This module builds the real thing.

It loads established reasoning benchmarks from the HuggingFace Hub at *runtime* and
normalizes their heterogeneous rows into one ``Task`` shape with a deterministic grader.
The blend intentionally spans difficulty so a per-query router has a routable gradient:

- **GSM8K** (grade-school math, numeric answer) — the easy-ish anchor; cheap usually suffices.
- **BBH** (Big-Bench-Hard reasoning) — medium; some cheap failures.
- **MMLU-Pro** (graduate-level multiple choice, 10 options) — hard; cheap fails more, full recovers.

``datasets`` is imported lazily inside the loader functions, so this module (and its
offline unit tests, which feed fixture rows to the adapters) import with no network and
without the dependency installed. Only ``load_source`` / ``load_mixed`` touch the Hub.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from agentfold.bench.route_survey import qa_correct

# --------------------------------------------------------------------------- model


@dataclass(frozen=True)
class Task:
    """One graded question, normalized across benchmarks.

    ``question`` is the full prompt shown to the model (for MC tasks it already includes
    the rendered options and a "respond with the letter" instruction). ``answer`` is the
    reference: an option letter for ``kind="mc"``, else a number/text string.
    """

    id: str
    question: str
    answer: str
    kind: str  # "mc" | "numeric" | "text"
    source: str
    choices: tuple[str, ...] = ()

    def as_example(self) -> dict[str, Any]:
        """Dict shape consumed by ``route_survey.run_survey`` (+ ``grade_example``)."""
        return {
            "id": self.id,
            "question": self.question,
            "answer": self.answer,
            "kind": self.kind,
            "source": self.source,
            "choices": list(self.choices),
        }


# --------------------------------------------------------------------------- grading

_PAREN_LETTER = re.compile(r"\(([A-Ja-j])\)")
_LABELLED_LETTER = re.compile(r"(?:ANSWER|OPTION|CHOICE)\s*(?:IS)?\s*[:\-]?\s*\(?([A-J])\)?")
_STANDALONE_LETTER = re.compile(r"\b([A-J])\b")


def _in_range(letter: str, n_choices: int) -> bool:
    if not letter:
        return False
    if n_choices <= 0:
        return "A" <= letter <= "J"
    return "A" <= letter <= chr(ord("A") + n_choices - 1)


def extract_letter(answer_text: str, n_choices: int = 0) -> str | None:
    """Best-effort extraction of the chosen option letter from a model answer.

    Tries, in order: the whole answer is a single letter; a "(C)" form; a labelled
    "Answer: C" form; the first standalone A-J letter. ``n_choices`` bounds the valid
    range (0 = any A-J, used when the option count is unknown, e.g. inline-choice BBH).
    """
    s = answer_text.strip()
    if len(s) == 1 and s.upper().isalpha():
        c = s.upper()
        return c if _in_range(c, n_choices) else None
    up = s.upper()
    for rx in (_PAREN_LETTER, _LABELLED_LETTER, _STANDALONE_LETTER):
        for m in rx.finditer(up):
            c = m.group(1).upper()
            if _in_range(c, n_choices):
                return c
    return None


def grade_example(answer_text: str, example: dict[str, Any]) -> bool:
    """Grade one model answer against an example dict (dispatch on ``kind``)."""
    kind = example.get("kind", "text")
    ref = str(example.get("answer", ""))
    if kind == "mc":
        n = len(example.get("choices") or ())
        got = extract_letter(answer_text, n)
        return got is not None and got == ref.strip().upper()
    # numeric + text reuse the route survey's deterministic grader
    return qa_correct(answer_text, ref)


def grade(task: Task, answer_text: str) -> bool:
    """Grade a model answer against a :class:`Task`."""
    return grade_example(answer_text, task.as_example())


# --------------------------------------------------------------------------- adapters
#
# Each adapter maps ONE raw benchmark row to a Task. They take plain dicts so they can be
# unit-tested offline with fixture rows that mirror each dataset's real schema.

_MC_INSTRUCTION = "Respond with only the letter of the correct option."
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _render_mc(stem: str, options: Sequence[str]) -> str:
    lines = [stem.strip(), ""]
    for i, opt in enumerate(options):
        lines.append(f"{chr(ord('A') + i)}) {opt}")
    lines.append("")
    lines.append(_MC_INSTRUCTION)
    return "\n".join(lines)


def adapt_mmlu_pro(row: dict[str, Any], idx: int = 0) -> Task:
    """`TIGER-Lab/MMLU-Pro`: fields question, options (list[str]), answer (letter)."""
    options = list(row["options"])
    answer = str(row["answer"]).strip().upper()
    qid = str(row.get("question_id", idx))
    return Task(
        id=f"mmlu_pro:{qid}",
        question=_render_mc(str(row["question"]), options),
        answer=answer,
        kind="mc",
        source="mmlu_pro",
        choices=tuple(options),
    )


def adapt_gsm8k(row: dict[str, Any], idx: int = 0) -> Task:
    """`openai/gsm8k` (main): question, answer ("<reasoning>\\n#### <number>")."""
    raw = str(row["answer"])
    final = raw.split("####")[-1].strip() if "####" in raw else raw.strip()
    nums = _NUM_RE.findall(final)
    number = nums[-1].replace(",", "") if nums else final
    return Task(
        id=f"gsm8k:{idx}",
        question=str(row["question"]).strip()
        + "\n\nAnswer with only the final number.",
        answer=number,
        kind="numeric",
        source="gsm8k",
        choices=(),
    )


def adapt_bbh(row: dict[str, Any], idx: int = 0, subtask: str = "") -> Task:
    """`lukaemon/bbh` config rows: input (str, options inline), target (str).

    Multiple-choice subtasks have targets like "(A)"; others have short strings
    ("Yes"/"No"/"valid"/a number). Grade MC by letter, the rest by text/number match.
    """
    target = str(row["target"]).strip()
    m = re.fullmatch(r"\(([A-Z])\)", target)
    sub = subtask or str(row.get("subtask", "bbh"))
    if m:
        return Task(
            id=f"bbh:{sub}:{idx}",
            question=str(row["input"]).strip() + "\n\n" + _MC_INSTRUCTION,
            answer=m.group(1),
            kind="mc",
            source="bbh",
            choices=(),  # option count unknown; letter bounded by 0 => any A-J
        )
    numeric = bool(_NUM_RE.fullmatch(target.replace(",", "")))
    return Task(
        id=f"bbh:{sub}:{idx}",
        question=str(row["input"]).strip() + "\n\nAnswer with only the final answer.",
        answer=target,
        kind="numeric" if numeric else "text",
        source="bbh",
        choices=(),
    )


# --------------------------------------------------------------------------- sampling

Adapter = Callable[[dict[str, Any], int], Task]


def sample_and_adapt(
    rows: Sequence[dict[str, Any]], adapter: Adapter, n: int, seed: int
) -> list[Task]:
    """Deterministically sample ``n`` rows (seeded) and adapt them to Tasks.

    Separated from Hub loading so it is unit-testable offline. If ``n`` exceeds the row
    count, all rows are used.
    """
    rng = random.Random(seed)
    k = min(n, len(rows))
    picked = rng.sample(list(rows), k) if k < len(rows) else list(rows)
    return [adapter(r, i) for i, r in enumerate(picked)]


# --------------------------------------------------------------------------- Hub loaders
#
# These are the only functions that touch the network / the datasets dependency.

# source name -> (hf dataset id, config, split, adapter)
_SOURCES: dict[str, tuple[str, str | None, str, Adapter]] = {
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", None, "test", adapt_mmlu_pro),
    "gsm8k": ("openai/gsm8k", "main", "test", adapt_gsm8k),
}

# BBH is multi-config (one per reasoning subtask); a representative discriminating few.
_BBH_SUBTASKS = (
    "logical_deduction_three_objects",
    "date_understanding",
    "reasoning_about_colored_objects",
)


def _load_rows(hf_id: str, config: str | None, split: str) -> list[dict[str, Any]]:
    from datasets import load_dataset as _hf_load  # lazy: no import at module load

    ds = _hf_load(hf_id, config, split=split) if config else _hf_load(hf_id, split=split)
    return [dict(r) for r in ds]


def load_source(name: str, n: int, *, seed: int = 0) -> list[Task]:
    """Load ``n`` tasks from one registered source (hits the Hub)."""
    if name == "bbh":
        return _load_bbh(n, seed=seed)
    if name not in _SOURCES:
        raise ValueError(f"unknown source {name!r}; known: {sorted(_SOURCES) + ['bbh']}")
    hf_id, config, split, adapter = _SOURCES[name]
    rows = _load_rows(hf_id, config, split)
    return sample_and_adapt(rows, adapter, n, seed)


def _load_bbh(n: int, *, seed: int) -> list[Task]:
    rng = random.Random(seed)
    per = max(1, n // len(_BBH_SUBTASKS))
    tasks: list[Task] = []
    for sub in _BBH_SUBTASKS:
        rows = _load_rows("lukaemon/bbh", sub, "test")
        picked = rng.sample(rows, min(per, len(rows)))
        tasks.extend(adapt_bbh(r, i, sub) for i, r in enumerate(picked))
    return tasks[:n]


# default "mixed reasoning" blend: spans easy -> hard for a routable gradient
DEFAULT_MIX: dict[str, int] = {"gsm8k": 16, "bbh": 16, "mmlu_pro": 18}


def load_mixed(
    spec: dict[str, int] | None = None, *, seed: int = 0
) -> list[Task]:
    """Load a reproducible mixed-reasoning blend (``{source: count}``)."""
    spec = spec or DEFAULT_MIX
    tasks: list[Task] = []
    for name, n in spec.items():
        tasks.extend(load_source(name, n, seed=seed))
    return tasks


def tasks_to_dataset(tasks: Sequence[Task]) -> list[dict[str, Any]]:
    """Convert Tasks to the example-dict list ``run_survey`` consumes."""
    return [t.as_example() for t in tasks]
