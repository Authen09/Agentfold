"""Worked examples: run the whole agentfold pipeline on every sample graph.

For each example graph this:
  1. analyzes it (compilable / partial / not-compilable + reasons), then
  2. if it is not a hard blocker, benches separate vs compiled OFFLINE with the
     FakeLLM (no key, no spend) and reports the input-cost saving.

Some partial graphs route on state produced by the original node *functions*
(which the simulator replaces with LLM calls), so the compiled run cannot
reproduce their routing — the driver catches that and says so, which is exactly
the Proposition 1(ii) limitation the analyzer flags.

Run it:  python -m examples.run_examples
"""

from __future__ import annotations

import importlib
import os
import tempfile

from agentfold.analyze import NOT_COMPILABLE, analyze_graph
from agentfold.bench.eval import bench
from agentfold.bench.metrics import constant
from agentfold.llm.client import BudgetedClient
from agentfold.llm.fake import FakeLLM

_DEFAULT_MODEL = "claude-haiku-5-5"

# Each example module exposes `graph` and a list of inputs (INPUTS or TRACE_INPUTS).
EXAMPLE_MODULES = [
    "linear",
    "rag_answer",
    "plan_execute",
    "branching",
    "dynamic_router",
    "reflection_loop",
    "multi_model",
    "tool_search",
    "fan_out",
    "human_review",
]


def _inputs_for(module) -> list[dict]:
    raw = getattr(module, "INPUTS", None) or getattr(module, "TRACE_INPUTS", None) or [{}]
    return [{"input": x} for x in raw]


def _make_client():
    return BudgetedClient(
        FakeLLM(), max_usd=1000.0, log_path=os.path.join(tempfile.mkdtemp(), "runs.jsonl")
    )


def run_example(name: str) -> dict:
    module = importlib.import_module(f"examples.graphs.{name}")
    report = analyze_graph(module.graph)
    row: dict = {
        "name": name,
        "verdict": report.verdict,
        "reasons": sorted(f.code for f in report.findings),
        "savings": None,
        "note": "",
    }
    if report.verdict == NOT_COMPILABLE:
        row["note"] = "not compiled"
        return row
    try:
        result = bench(
            report.workflow,
            _inputs_for(module),
            make_client=_make_client,
            model=_DEFAULT_MODEL,
            metric=constant(),
            default_model=_DEFAULT_MODEL,
        )
        row["savings"] = result.input_cost_saved_pct
    except Exception as exc:  # noqa: BLE001 - a demo driver reports, never crashes
        row["note"] = f"bench skipped: {type(exc).__name__}"
    return row


def main() -> int:
    rows = [run_example(name) for name in EXAMPLE_MODULES]
    name_w = max(len(r["name"]) for r in rows)
    print(f"{'example':<{name_w}}  {'verdict':<15} {'input saved':>11}  reasons / note")
    print("-" * (name_w + 44))
    for r in rows:
        saved = f"{r['savings']:.1f}%" if r["savings"] is not None else "—"
        parts = [", ".join(r["reasons"])] if r["reasons"] else []
        if r["note"]:
            parts.append(r["note"])
        print(f"{r['name']:<{name_w}}  {r['verdict']:<15} {saved:>11}  {'; '.join(parts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
