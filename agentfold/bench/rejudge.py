"""Re-judge saved workflow outputs with one or more judge models.

Phase 1's inline judge was Haiku grading Haiku — a weak self-judge. This tool
loads the *same* final outputs captured during a measurement run and re-grades
them with a stronger, independent model (e.g. Sonnet), so the judge model is the
only thing that changes. If a stronger judge reverses the verdict, the apparent
quality drop was a self-judge / length artifact; if it agrees, the drop is real.

Outputs are read from a file written by ``run.py --save-outputs`` (gitignored,
since it contains model content). Judging still goes through the BudgetedClient,
so it is capped and logged (counts only) like every other call.

Usage:
    python -m agentfold.bench.rejudge --provider anthropic \
        --outputs runs/phase1_outputs.json \
        --judge-model claude-haiku-5-5 --judge-model claude-sonnet-5-5 \
        --max-usd 2 --out docs/phase1_rejudge.md
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import UTC, datetime
from pathlib import Path

from ..llm.client import BudgetedClient
from ..llm.fake import FakeLLM
from ..llm.types import BudgetExceeded, Provider
from .harness import judge_quality
from .run import load_env_file

_VERDICTS = ("compiled_better", "equal", "compiled_worse", "uncertain")


def _build_provider(name: str) -> Provider:
    if name == "fake":
        return FakeLLM()
    if name == "anthropic":
        from ..llm.anthropic import AnthropicProvider

        # Verdict-first prompt: the VERDICT line comes before any reasoning, so a
        # small cap captures it (truncation can only cut trailing reasoning, never
        # the verdict) while trimming output cost.
        return AnthropicProvider(max_tokens=24, effort="low", thinking=False)
    raise ValueError(f"unknown provider: {name}")


def _empty_tally() -> dict[str, int]:
    return dict.fromkeys(_VERDICTS, 0)


def no_loss_pct(tally: dict[str, int]) -> float:
    n = sum(tally.values())
    if not n:
        return 0.0
    return 100.0 * (tally["compiled_better"] + tally["equal"]) / n


def judge_outputs(
    records: list[dict[str, str]],
    client: BudgetedClient,
    judge_model: str,
    *,
    seed: int = 0,
) -> dict[str, dict[str, int]]:
    """Judge every record with ``judge_model``; return per-workflow tallies.

    A fresh RNG seeded identically per model means the A/B presentation order is
    the same across judge models, so differences come from the judge, not order.
    """
    rng = random.Random(seed)
    by_wf: dict[str, dict[str, int]] = {}
    for rec in records:
        wf = rec["workflow"]
        tally = by_wf.setdefault(wf, _empty_tally())
        verdict = judge_quality(
            client,
            judge_model,
            rec["task"],
            rec["baseline_out"],
            rec["compiled_out"],
            rng,
            label=f"{wf}/rejudge/{judge_model}",
        )
        tally[verdict] += 1
    return by_wf


def format_report(
    results: dict[str, dict[str, dict[str, int]]], *, provider: str, spent_usd: float
) -> str:
    """results: {judge_model: {workflow: tally}}."""
    lines: list[str] = []
    lines.append("# Phase 1 — Re-judge with independent judge models\n")
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines.append(
        f"**Run:** {stamp}  |  **Provider:** `{provider}`  "
        f"|  **Total spend:** ${spent_usd:.4f}\n"
    )
    lines.append(
        "Same captured outputs, judged by each model below. Order-randomized with "
        "an identical seed across models, so the judge model is the only variable. "
        "'No-loss %' = compiled judged better or equal.\n"
    )

    for jmodel, by_wf in results.items():
        lines.append(f"## Judge: `{jmodel}`\n")
        lines.append(
            "| Workflow | Judged | Compiled better | Equal | Compiled worse "
            "| Uncertain | No-loss % |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for wf, t in by_wf.items():
            n = sum(t.values())
            lines.append(
                f"| {wf} | {n} | {t['compiled_better']} | {t['equal']} | "
                f"{t['compiled_worse']} | {t['uncertain']} | {no_loss_pct(t):.0f}% |"
            )
        lines.append("")

    # Side-by-side no-loss comparison across judges.
    workflows: list[str] = []
    for by_wf in results.values():
        for wf in by_wf:
            if wf not in workflows:
                workflows.append(wf)
    if len(results) > 1 and workflows:
        lines.append("## No-loss % by judge (side by side)\n")
        header = "| Workflow | " + " | ".join(f"`{m}`" for m in results) + " |"
        lines.append(header)
        lines.append("|---" * (len(results) + 1) + "|")
        for wf in workflows:
            cells = [
                f"{no_loss_pct(results[m].get(wf, _empty_tally())):.0f}%" for m in results
            ]
            lines.append(f"| {wf} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Re-judge saved outputs")
    ap.add_argument("--provider", choices=["fake", "anthropic"], default="fake")
    ap.add_argument("--outputs", default="runs/phase1_outputs.json")
    ap.add_argument(
        "--judge-model", action="append", default=None, help="repeatable"
    )
    ap.add_argument("--max-usd", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    path = Path(args.outputs)
    if not path.exists():
        print(f"ERROR: outputs file not found: {path}", file=sys.stderr)
        return 2
    records: list[dict[str, str]] = json.loads(path.read_text(encoding="utf-8"))
    if not records:
        print("ERROR: outputs file is empty", file=sys.stderr)
        return 2

    judge_models = args.judge_model or ["claude-haiku-5-5"]

    if args.provider == "anthropic":
        load_env_file(".env")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print(
                "ERROR: provider=anthropic but ANTHROPIC_API_KEY is not set.",
                file=sys.stderr,
            )
            return 2

    client = BudgetedClient(_build_provider(args.provider), max_usd=args.max_usd)
    results: dict[str, dict[str, dict[str, int]]] = {}
    for jm in judge_models:
        try:
            results[jm] = judge_outputs(records, client, jm, seed=args.seed)
            print(f"[ok] judged with {jm} (spend ${client.spent_usd:.4f})", file=sys.stderr)
        except BudgetExceeded as e:
            print(f"[BUDGET] {e}", file=sys.stderr)
            break

    report = format_report(results, provider=args.provider, spent_usd=client.spent_usd)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(report)
    print(
        f"\n[spend] ${client.spent_usd:.4f} of ${client.max_usd:.2f} cap",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
