"""`agentfold route` runner: report BOTH savings on one dataset (ROUTER_PROJECT.md §1, Phase 6).

The two levers stack:
  * **compile** (agentfold) — fold a multi-node workflow into one cached conversation, cutting
    repeated-context (input) cost. Measured by ``bench`` (separate vs compiled).
  * **route** (this layer) — send easy queries to a CHEAP tier and escalate only when a verifier
    is unsure, cutting the big-model spend. Measured by ``route_bench`` (always-full vs cascade).

``route_report`` runs both over the same dataset and returns a combined view, so a user sees
"here's what you'd save from compiling AND from routing" (the free-audit pitch). Every cost is
net of overhead and carries a quality (hard rules #2/#9).
"""
from __future__ import annotations

import statistics
from collections.abc import Callable
from typing import Any

from agentfold.bench import route_bench as rb
from agentfold.bench.tasksets import grade_example
from agentfold.ir import Workflow


def route_report(
    workflow: Workflow,
    examples: list[dict[str, Any]],
    *,
    make_client: Callable[[], Any],
    cheap_model: str,
    full_model: str,
    compile_model: str,
    metric: Any,
    verify_model: str | None = None,
    default_model: str = "",
    prices: Any = None,
    gate_frac: float = 0.97,
) -> dict[str, Any]:
    """Measure route-saving (cascade vs always-full) and compile-saving (separate vs compiled)."""
    # --- route-saving: run cheap+full+verifier once, derive strategies ---
    items = rb.measure_bench_items(
        examples, make_client=make_client, cheap_model=cheap_model, full_model=full_model,
        verify_model=verify_model or cheap_model, example_grader=grade_example,
    )
    thr = int(statistics.median(i.features["word_count"] for i in items)) if items else 0
    ac, naive = rb.always_cheap(items), rb.naive_heuristic(items, rb.by_word_count(thr))
    casc, af, orc = rb.cascade(items), rb.always_full(items), rb.oracle(items)
    gate = rb.quality_gate(casc, af, naive, frac=gate_frac)
    route_saved_pct = (1 - casc.cost_usd / af.cost_usd) * 100 if af.cost_usd else 0.0

    # --- compile-saving: separate vs compiled on the same questions ---
    from agentfold.bench.eval import bench

    bench_ds = [{"input": str(ex["question"]), "reference": str(ex.get("answer", ""))}
                for ex in examples]
    bres = bench(workflow, bench_ds, make_client=make_client, model=compile_model,
                 metric=metric, default_model=default_model, prices=prices)
    compile_saved_pct = bres.input_cost_saved_pct

    stacked_pct = (1 - (1 - compile_saved_pct / 100) * (1 - route_saved_pct / 100)) * 100
    return {
        "n": len(items),
        "naive_threshold_words": thr,
        "route": {s.name: s.as_dict() for s in (ac, naive, casc, af, orc)},
        "route_gate": gate,
        "route_saved_pct": round(route_saved_pct, 2),
        "compile": bres.as_dict(),
        "compile_saved_pct": round(compile_saved_pct, 2),
        "stacked_saved_pct": round(stacked_pct, 2),
    }
