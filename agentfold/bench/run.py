"""Phase 1 runner: execute the original-vs-compiled comparison and write a report.

Usage (offline dry run, no key, no spend):
    python -m agentfold.bench.run --provider fake --workflow all --examples 5

Live measurement (needs ANTHROPIC_API_KEY in the environment; spends money):
    python -m agentfold.bench.run --provider anthropic --model claude-haiku-5-5 \
        --workflow reflection --examples 2 --trials 1 --max-usd 2 --out docs/phase1_results.md

The AGENTFOLD_MAX_USD cap (or --max-usd) aborts the run with BudgetExceeded; a
partial report is still written.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from ..llm.client import BudgetedClient
from ..llm.fake import FakeLLM
from ..llm.types import BudgetExceeded, Provider
from .harness import Comparison, compare
from .workflows import WORKFLOWS


def load_env_file(path: str = ".env") -> None:
    """Load KEY=VALUE lines from a .env file into os.environ (no overwrite).

    Dependency-free. Existing environment variables win. Values may be quoted.
    Never logs or prints values.
    """
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _build_provider(name: str, model: str) -> Provider:
    if name == "fake":
        return FakeLLM()
    if name == "anthropic":
        from ..llm.anthropic import AnthropicProvider

        return AnthropicProvider(max_tokens=512, effort="low", thinking=False)
    raise ValueError(f"unknown provider: {name}")


def _fmt_int(n: int) -> str:
    return f"{n:,}"


def format_report(
    comparisons: list[Comparison], *, provider: str, spent_usd: float, note: str = ""
) -> str:
    simulated = provider == "fake"
    lines: list[str] = []
    lines.append("# Phase 1 — Real savings measurement\n")
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines.append(
        f"**Run:** {stamp}  |  **Provider:** `{provider}`  "
        f"|  **Total spend:** ${spent_usd:.4f}\n"
    )
    if simulated:
        lines.append(
            "> **SIMULATED RUN (provider=fake).** These numbers come from FakeLLM's "
            "caching simulator, NOT the real API. They prove the pipeline and show the "
            "*direction* of savings only. Do not cite as measured savings.\n"
        )
    if note:
        lines.append(f"> **Note:** {note}\n")

    lines.append("## Results\n")
    lines.append(
        "| Workflow | Mode | Input tok | Cache read | Output tok "
        "| Input $ | Output $ | Total $ | Latency (s) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for c in comparisons:
        for ms in (c.separate, c.compiled):
            lines.append(
                f"| {c.workflow} | {ms.mode} | {_fmt_int(ms.usage.input_tokens)} | "
                f"{_fmt_int(ms.usage.cache_read_tokens)} | {_fmt_int(ms.usage.output_tokens)} | "
                f"{ms.input_cost_usd:.5f} | {ms.output_cost_usd:.5f} | {ms.cost_usd:.5f} | "
                f"{ms.latency_s:.2f} |"
            )
    lines.append("")

    lines.append("## Savings (compiled vs separate)\n")
    lines.append(
        "**Input-cost savings** is the clean measure of the caching effect. "
        "**Total-cost savings** also reflects any output-token differences between "
        "modes, which are a confound (the compiled run can generate more or fewer "
        "output tokens than the baseline).\n"
    )
    lines.append(
        "| Workflow | Examples×Trials | Input-cost savings | Total-cost savings "
        "| Uncached-input-token savings |"
    )
    lines.append("|---|---|---|---|---|")
    for c in comparisons:
        lines.append(
            f"| {c.workflow} | {c.n_examples}×{c.trials} | "
            f"{c.input_cost_savings_pct:+.1f}% | {c.cost_savings_pct:+.1f}% | "
            f"{c.input_token_savings_pct:+.1f}% |"
        )
    lines.append("")

    lines.append("## Conclusion\n")
    if comparisons:
        avg_in = sum(c.input_cost_savings_pct for c in comparisons) / len(comparisons)
        avg_tot = sum(c.cost_savings_pct for c in comparisons) / len(comparisons)
        best = max(comparisons, key=lambda c: c.input_cost_savings_pct)
        worst = min(comparisons, key=lambda c: c.input_cost_savings_pct)
        verb = "SIMULATED" if simulated else "Measured"
        lines.append(
            f"{verb} average **input-cost savings** (the caching effect) across "
            f"{len(comparisons)} workflow(s): **{avg_in:+.1f}%** "
            f"(best: {best.workflow} {best.input_cost_savings_pct:+.1f}%; "
            f"worst: {worst.workflow} {worst.input_cost_savings_pct:+.1f}%). "
            f"Average total-cost savings (incl. output differences): {avg_tot:+.1f}%. "
            "Savings come from the compiled single conversation reading its growing "
            "prefix from cache; the baseline (separate agents, no cross-call caching) "
            "re-sends overlapping context at full input price."
        )
        if not simulated:
            lines.append(
                "\n\n**Honest caveats:** (1) these are structural reproductions, not "
                "the exact tutorial graphs; (2) output-token counts differ between "
                "modes, so total-cost savings is partly a non-caching effect — "
                "input-cost savings is the clean number; (3) quality equivalence is "
                "not yet graded (an LLM-judge pass is the next step); (4) the cache "
                "discount, hence savings, varies by model; (5) small example/trial "
                "counts are noisy. Any case with little/no savings or quality loss "
                "must be reported here."
            )
    else:
        lines.append("No comparisons completed.")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="agentfold Phase 1 measurement")
    ap.add_argument("--provider", choices=["fake", "anthropic"], default="fake")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--workflow", default="all", help="workflow name or 'all'")
    ap.add_argument("--examples", type=int, default=5)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--max-usd", type=float, default=None)
    ap.add_argument("--out", default=None, help="write report to this path")
    args = ap.parse_args(argv)

    names = list(WORKFLOWS) if args.workflow == "all" else [args.workflow]

    if args.provider == "anthropic":
        load_env_file(".env")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print(
                "ERROR: provider=anthropic but ANTHROPIC_API_KEY is not set.\n"
                "Put it in a .env file (ANTHROPIC_API_KEY=sk-ant-...) — .env is gitignored.",
                file=sys.stderr,
            )
            return 2

    provider = _build_provider(args.provider, args.model)
    client = BudgetedClient(provider, max_usd=args.max_usd)

    comparisons: list[Comparison] = []
    note = ""
    try:
        for name in names:
            wf = WORKFLOWS[name]
            comparisons.append(
                compare(wf, client, args.model, n_examples=args.examples, trials=args.trials)
            )
    except BudgetExceeded as e:
        note = f"Run halted early by budget cap: {e}"
        print(f"[BUDGET] {e}", file=sys.stderr)

    report = format_report(
        comparisons, provider=args.provider, spent_usd=client.spent_usd, note=note
    )
    if args.out:
        from pathlib import Path

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(report)
    print(
        f"\n[spend] ${client.spent_usd:.4f} of ${client.max_usd:.2f} cap "
        f"| log: {client.log_path}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
