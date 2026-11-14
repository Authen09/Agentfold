"""Phase 5 equivalence + eval harness: separate (baseline) vs compiled.

Runs a workflow two ways on a golden set and reports quality, tokens, USD, and
latency, with a regression gate that fails if compiling drops quality by more
than a configurable threshold.

The two modes are the *same* :class:`SingleAgentRunner`, differing only in which
nodes are folded into the shared cached conversation:

* **separate** (baseline) — every node is a fallback, i.e. its own un-cached
  call that re-sends the context so far. This is the naive multi-agent baseline
  the paper and Phase 1 compare against. (It is the measurable stand-in for
  "running the original graph": the original's arbitrary node functions call
  their own LLMs and cannot be metered through our budgeted client.)
* **compiled** — all nodes fold into one growing, cached conversation.

The input-cost saving is the clean caching metric (output length is a separate
confound), matching Phase 1. Every call goes through the budgeted client, so cost
is measured, never guessed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from agentfold.bench.metrics import Metric
from agentfold.compile import compile
from agentfold.ir import Workflow
from agentfold.llm.pricing import ModelPrice, cost_breakdown


@dataclass
class ModeStats:
    mode: str  # "separate" | "compiled"
    metric_mean: float
    n_runs: int
    n_calls: int
    total_usd: float
    input_usd: float
    total_tokens: int
    latency_s: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "metric_mean": round(self.metric_mean, 4),
            "n_runs": self.n_runs,
            "n_calls": self.n_calls,
            "total_usd": round(self.total_usd, 6),
            "input_usd": round(self.input_usd, 6),
            "total_tokens": self.total_tokens,
            "latency_s": round(self.latency_s, 4),
        }


@dataclass
class BenchResult:
    separate: ModeStats
    compiled: ModeStats
    input_cost_saved_pct: float
    total_cost_saved_pct: float
    quality_drop: float
    max_quality_drop: float
    gate_passed: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "separate": self.separate.as_dict(),
            "compiled": self.compiled.as_dict(),
            "input_cost_saved_pct": round(self.input_cost_saved_pct, 2),
            "total_cost_saved_pct": round(self.total_cost_saved_pct, 2),
            "quality_drop": round(self.quality_drop, 4),
            "max_quality_drop": self.max_quality_drop,
            "gate_passed": self.gate_passed,
        }


def _pct(base: float, new: float) -> float:
    return ((base - new) / base * 100.0) if base else 0.0


def check_gate(quality_drop: float, max_quality_drop: float) -> bool:
    """The regression gate: pass iff quality did not drop more than allowed."""
    return quality_drop <= max_quality_drop


def _run_mode(
    mode: str,
    runner: Any,
    dataset: list[dict[str, Any]],
    metric: Metric,
    trials: int,
    model: str,
    prices: dict[str, ModelPrice] | None,
) -> ModeStats:
    scores: list[float] = []
    latency = 0.0
    reset = getattr(runner.client.provider, "reset_cache", None)
    for _ in range(trials):
        for example in dataset:
            # Each example is an independent conversation: start cold so one
            # example's cached prefix never subsidizes the next (fair cost).
            if callable(reset):
                reset()
            payload = example["input"]
            t0 = time.monotonic()
            result = runner.run(payload)
            latency += time.monotonic() - t0
            answer = result.steps[-1].output if result.steps else ""
            scores.append(metric(answer, example))
    client = runner.client
    input_usd, _ = cost_breakdown(model, client.usage_total, prices)
    return ModeStats(
        mode=mode,
        metric_mean=(sum(scores) / len(scores)) if scores else 0.0,
        n_runs=len(scores),
        n_calls=client.n_calls,
        total_usd=client.spent_usd,
        input_usd=input_usd,
        total_tokens=client.usage_total.total_input + client.usage_total.output_tokens,
        latency_s=latency,
    )


def evaluate_run(
    workflow: Workflow,
    dataset: list[dict[str, Any]],
    *,
    fallback_nodes: set[str] | frozenset[str] | list[str],
    make_client: Any,
    model: str,
    metric: Metric,
    trials: int = 1,
    default_model: str = "",
    prices: dict[str, ModelPrice] | None = None,
) -> ModeStats:
    """Run ONE compilation config (a specific fallback set) over the dataset.

    The building block the optimizer searches over: ``fallback_nodes=set()`` is
    fully compiled, ``=all nodes`` is the separate baseline, anything between is a
    selective compile.
    """
    fb = set(fallback_nodes)
    if not fb:
        mode = "compiled"
    elif fb == set(workflow.nodes):
        mode = "separate"
    else:
        mode = "mixed"
    runner = compile(
        workflow, make_client(), fallback_nodes=list(fb), default_model=default_model
    )
    return _run_mode(mode, runner, dataset, metric, trials, model, prices)


def bench(
    workflow: Workflow,
    dataset: list[dict[str, Any]],
    *,
    make_client: Any,
    model: str,
    metric: Metric,
    trials: int = 1,
    max_quality_drop: float = 0.05,
    default_model: str = "",
    prices: dict[str, ModelPrice] | None = None,
) -> BenchResult:
    """Compare separate vs compiled execution of ``workflow`` over ``dataset``.

    ``make_client`` is a zero-arg factory returning a fresh budgeted client, so
    each mode's spend is measured independently. ``model`` is the single model the
    workflow runs on (used to split input vs output cost). The regression gate
    fails if ``separate.metric_mean - compiled.metric_mean > max_quality_drop``.
    """
    if trials < 1:
        raise ValueError("trials must be >= 1")
    # Require an explicit "input" so reference/label fields are never fed to the
    # model as part of the task (which would leak the answer and inflate quality).
    missing = [i for i, ex in enumerate(dataset) if "input" not in ex]
    if missing:
        raise ValueError(
            f"examples at index {missing[:5]} have no 'input' key; each golden "
            'example must be {"input": <graph input>, ...}'
        )
    all_nodes = list(workflow.nodes)

    separate = _run_mode(
        "separate",
        compile(workflow, make_client(), fallback_nodes=all_nodes, default_model=default_model),
        dataset, metric, trials, model, prices,
    )
    compiled = _run_mode(
        "compiled",
        compile(workflow, make_client(), fallback_nodes=None, default_model=default_model),
        dataset, metric, trials, model, prices,
    )

    quality_drop = separate.metric_mean - compiled.metric_mean
    return BenchResult(
        separate=separate,
        compiled=compiled,
        input_cost_saved_pct=_pct(separate.input_usd, compiled.input_usd),
        total_cost_saved_pct=_pct(separate.total_usd, compiled.total_usd),
        quality_drop=quality_drop,
        max_quality_drop=max_quality_drop,
        gate_passed=check_gate(quality_drop, max_quality_drop),
    )
