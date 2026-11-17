"""Cheap query features for routing — NO LLM call (ROUTER_PROJECT.md §4).

These are the zero-cost signals a predict-then-route policy can look at before deciding
a tier. Phase 1 already showed that length/keyword signals alone do NOT capture the
oracle's savings, so these are a baseline feature set, not a finished classifier — the
honest routing win is expected to come from the cascade (Phase 3), not from these.
"""
from __future__ import annotations

import re
from typing import Any

_NUM = re.compile(r"-?\d+(?:\.\d+)?")

# Light difficulty hints; intentionally small (keep it simple, hard rule #8).
MATH_KEYWORDS = frozenset({
    "calculate", "compute", "sum", "product", "divide", "multiply", "percent",
    "average", "mean", "median", "probability", "equation", "solve", "derivative",
    "integral", "factorial", "prime",
})


def extract_features(query: str) -> dict[str, Any]:
    """Return cheap, LLM-free features describing a query."""
    lower = query.lower()
    words = query.split()
    return {
        "char_len": len(query),
        "word_count": len(words),
        "has_question_mark": "?" in query,
        "n_numbers": len(_NUM.findall(query)),
        "has_math_keyword": any(k in lower for k in MATH_KEYWORDS),
    }
