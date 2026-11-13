"""Task metrics and golden-set loading for the Phase 5 eval harness.

A metric scores one run's answer against its golden example:
``metric(answer: str, example: dict) -> float`` in ``[0, 1]``. Users bring their
own; these built-ins cover the common cases and keep the CLI usable without code.

A golden set is JSONL, one example per line. Each example is a dict with an
``"input"`` (the dict passed to the graph) and whatever reference field the metric
needs, e.g. ``{"input": {"topic": "otters"}, "reference": "..."}``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

Metric = Callable[[str, dict[str, Any]], float]


def exact_match(reference_key: str = "reference") -> Metric:
    """1.0 iff the answer equals the reference (whitespace-trimmed), else 0.0."""

    def metric(answer: str, example: dict[str, Any]) -> float:
        return float(answer.strip() == str(example.get(reference_key, "")).strip())

    return metric


def contains(reference_key: str = "reference") -> Metric:
    """1.0 iff the reference string appears in the answer (case-insensitive)."""

    def metric(answer: str, example: dict[str, Any]) -> float:
        return float(str(example.get(reference_key, "")).lower() in answer.lower())

    return metric


def constant(value: float = 1.0) -> Metric:
    """Ignore the answer — for cost-only runs where quality is not being scored."""

    def metric(answer: str, example: dict[str, Any]) -> float:
        return value

    return metric


BUILTINS: dict[str, Callable[[str], Metric]] = {
    "exact": exact_match,
    "contains": contains,
    "none": lambda _key: constant(1.0),
}


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSONL golden set into a list of example dicts (skips blank lines)."""
    examples: list[dict[str, Any]] = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{i}: invalid JSON: {e}") from e
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{i}: each line must be a JSON object")
        examples.append(obj)
    if not examples:
        raise ValueError(f"{path}: golden set is empty")
    return examples
