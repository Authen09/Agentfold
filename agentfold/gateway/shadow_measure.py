"""Shadow-mode measurement: replay prompts through the cascade and report the
would-be route saving on real traffic — the validation instrument (design §3).

For each prompt the cascade runs cheap -> verify -> full (shadow mode always
computes full too, at zero quality risk) and records what *active* routing WOULD
have cost versus always sending full. Aggregated, that is the honest saving a
team would get by flipping the key to active — measured on their own prompts,
never assumed.

``measure()`` is the pure core (FakeLLM-tested offline). ``main()`` wires it to a
real ``BudgetedClient(AnthropicProvider())`` for a live run.

Usage:
    python -m agentfold.gateway.shadow_measure prompts.jsonl \
        --cheap claude-haiku-5-5 --full claude-sonnet-5-5 --verifier binary

where prompts.jsonl has one JSON object per line, either an OpenAI request shape
``{"messages": [...]}`` or a shorthand ``{"prompt": "..."}``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agentfold.gateway.agreement import (
    Agreement,
    make_heuristic_agreement,
    make_llm_agreement,
)
from agentfold.gateway.route_call import route_call
from agentfold.gateway.translate import openai_to_internal
from agentfold.llm.types import BudgetExceeded, Message
from agentfold.route.verifier import (
    Verdict,
    Verifier,
    make_heuristic_verifier,
    make_llm_verifier,
    make_scored_verifier,
)

# (system, messages, has_tools). has_tools is optional for older 2-tuple callers.
Prompt = tuple[str | None, list[Message]] | tuple[str | None, list[Message], bool]


@dataclass
class ShadowSummary:
    n: int
    always_full_usd: float  # cost of sending every prompt to full (today's bill)
    would_be_usd: float  # cost active routing would incur (cheap/verify/escalate)
    saving_usd: float  # always_full - would_be
    saving_pct: float  # saving as a % of always-full
    escalation_rate: float  # fraction of prompts that would escalate to full
    actual_spend_usd: float  # what this shadow run actually spent (cheap+verify+full)
    stopped_early: bool = False  # True if the budget backstop halted the run partway
    agreement_judged: int = 0  # prompts whose cheap-vs-full agreement was judged
    agreement_rate: float = 0.0  # of those, fraction where cheap agreed with full

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("always_full_usd", "would_be_usd", "saving_usd", "actual_spend_usd"):
            d[k] = round(d[k], 8)
        d["saving_pct"] = round(d["saving_pct"], 2)
        d["escalation_rate"] = round(d["escalation_rate"], 4)
        return d


def build_verifier(mode: str, client: Any, cheap_model: str) -> Verifier:
    if mode == "off":
        return lambda _q, _a: Verdict(True, "off")
    if mode == "heuristic":
        return make_heuristic_verifier()
    if mode == "binary":
        return make_llm_verifier(client, cheap_model, label="gateway:verify")
    if mode == "scored":
        return make_scored_verifier(client, cheap_model, label="gateway:verify")
    raise ValueError(f"unknown verifier mode {mode!r}")


def load_prompts(path: str | Path) -> list[Prompt]:
    """Parse a JSONL file of ``{"messages":[...]}`` or ``{"prompt":"..."}`` lines."""
    prompts: list[Prompt] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if "messages" in obj:
            system, messages, has_tools, _alias, _stream = openai_to_internal(obj)
        else:
            system = obj.get("system")
            messages = [{"role": "user", "content": str(obj["prompt"])}]
            has_tools = bool(obj.get("tools") or obj.get("functions"))
        prompts.append((system, messages, has_tools))
    return prompts


def measure(
    client: Any,
    prompts: list[Prompt],
    *,
    cheap_model: str,
    full_model: str,
    verifier: Verifier,
    agreement: Agreement | None = None,
) -> tuple[ShadowSummary, list[dict[str, Any]]]:
    """Run every prompt in shadow mode; return the aggregate summary + per-row data.

    Per-row data holds only costs and the would-be tier — never prompt content —
    so it is safe to persist (same posture as the client's runs/*.jsonl logs).
    """
    full_sum = would_sum = spend = 0.0
    escalations = 0
    agree_judged = agree_count = 0
    stopped_early = False
    rows: list[dict[str, Any]] = []
    for i, item in enumerate(prompts):
        system, messages = item[0], item[1]
        has_tools = item[2] if len(item) > 2 else False
        try:
            r = route_call(
                # Tool requests are not routable (no final answer to verify) ->
                # measured as passthrough to full = zero saving, never overstated.
                client, system=system, messages=messages, has_tools=has_tools,
                mode="shadow", cheap_model=cheap_model, full_model=full_model,
                verifier=verifier, agreement=agreement,
            )
        except BudgetExceeded:
            # Spend backstop hit: keep every row measured so far, stop cleanly.
            stopped_early = True
            break
        if r.would_be_agree is not None:
            agree_judged += 1
            if r.would_be_agree:
                agree_count += 1
        would_be = r.would_be_cost_usd or 0.0
        saving = r.would_be_saving_usd or 0.0
        full_cost = would_be + saving  # shadow records saving = full - would_be
        full_sum += full_cost
        would_sum += would_be
        spend += r.cost_usd
        if r.would_be_tier == "full":
            escalations += 1
        rows.append(
            {
                "i": i,
                "would_be_tier": r.would_be_tier,
                "would_be_usd": round(would_be, 8),
                "full_usd": round(full_cost, 8),
                "saving_usd": round(saving, 8),
                "would_be_agree": r.would_be_agree,
            }
        )
    n = len(rows)  # prompts actually processed (may be < len(prompts) if stopped early)
    saving_total = full_sum - would_sum
    return (
        ShadowSummary(
            n=n,
            always_full_usd=full_sum,
            would_be_usd=would_sum,
            saving_usd=saving_total,
            saving_pct=(saving_total / full_sum * 100.0) if full_sum else 0.0,
            escalation_rate=(escalations / n) if n else 0.0,
            actual_spend_usd=spend,
            stopped_early=stopped_early,
            agreement_judged=agree_judged,
            agreement_rate=(agree_count / agree_judged) if agree_judged else 0.0,
        ),
        rows,
    )


def _format(summary: ShadowSummary, *, cheap: str, full: str, verifier: str) -> str:
    s = summary
    return (
        "\n=== agentfold gateway — shadow measurement ===\n"
        f"prompts:            {s.n}\n"
        f"cheap / full:       {cheap} / {full}   (verifier: {verifier})\n"
        f"always-full cost:   ${s.always_full_usd:.6f}   (today's bill for these prompts)\n"
        f"routed (would-be):  ${s.would_be_usd:.6f}   (active routing)\n"
        f"would-be SAVING:    ${s.saving_usd:.6f}   ({s.saving_pct:.1f}% of always-full)\n"
        + (
            f"QUALITY (agree):    {s.agreement_rate * 100:.1f}%  cheap-vs-full agreement "
            f"(judged {s.agreement_judged}/{s.n})\n"
            f"  -> headline: {s.saving_pct:.0f}% cheaper at {s.agreement_rate * 100:.0f}% "
            f"agreement with the full model, on these prompts.\n"
            if s.agreement_judged
            else "QUALITY (agree):    not measured (agreement off)\n"
        )
        + f"escalation rate:    {s.escalation_rate * 100:.1f}%  (prompts that would go to full)\n"
        f"actual shadow spend:${s.actual_spend_usd:.6f}  (cheap+verify+full this run)\n"
        + ("** STOPPED EARLY: AGENTFOLD_MAX_USD backstop hit; results are partial. **\n"
           if s.stopped_early else "")
        + "(saving is measured on these prompts; it is not a guarantee for other traffic.)\n"
    )


def main(argv: list[str] | None = None) -> int:
    import argparse

    from agentfold.gateway._env import load_dotenv

    ap = argparse.ArgumentParser(description="Measure would-be route saving in shadow mode.")
    ap.add_argument("prompts", help="JSONL of {'messages':[...]} or {'prompt':'...'} per line")
    ap.add_argument("--cheap", default="claude-haiku-5-5")
    ap.add_argument("--full", default="claude-sonnet-5-5")
    ap.add_argument(
        "--verifier", default="binary", choices=["heuristic", "binary", "scored", "off"]
    )
    ap.add_argument(
        "--agreement", default="heuristic", choices=["off", "heuristic", "llm"],
        help="quality judge: cheap-vs-full agreement (heuristic=free, llm=metered)",
    )
    ap.add_argument("--limit", type=int, default=0, help="only the first N prompts")
    ap.add_argument("--out", default="", help="write per-row results JSONL (no prompt content)")
    args = ap.parse_args(argv)

    load_dotenv()
    from agentfold.llm.anthropic import AnthropicProvider
    from agentfold.llm.client import BudgetedClient

    # BudgetedClient reads AGENTFOLD_MAX_USD as the hard spend backstop.
    client = BudgetedClient(AnthropicProvider())
    prompts = load_prompts(args.prompts)
    if args.limit:
        prompts = prompts[: args.limit]
    verifier = build_verifier(args.verifier, client, args.cheap)
    if args.agreement == "off":
        agreement: Agreement | None = None
    elif args.agreement == "llm":
        agreement = make_llm_agreement(client, args.cheap, label="gateway:agree")
    else:
        agreement = make_heuristic_agreement()

    summary, rows = measure(
        client, prompts, cheap_model=args.cheap, full_model=args.full,
        verifier=verifier, agreement=agreement,
    )
    print(_format(summary, cheap=args.cheap, full=args.full, verifier=args.verifier))
    if args.out:
        with Path(args.out).open("w", encoding="utf-8") as fh:
            fh.write(json.dumps({"summary": summary.as_dict()}) + "\n")
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        print(f"per-row results written to {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
