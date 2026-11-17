# agentfold-budget — Phase 1: Baselines (the bar to beat)

**Status:** complete · **Decision:** STOP — do **not** build the dual-level planner (null result = shippable)
**Date:** 2026-11-18 · **Phase 1 survey spend:** $3.62 (clean survey) · spike wallet burn ≈ $7.1 total

> Phase 1 asks the real go/no-go (BUDGET_PROJECT.md §B3): measure Acc@B for the standard
> strategies, and **if the one-line Budget-Aware Prompt already captures most of the achievable
> gain, the dual-level planner isn't worth building → stop.** Every number is accuracy with the
> cost that bought it (hard rule #9); each query is capped by `BudgetedClient(max_usd=B)`.

## Setup

Same substrate as Phase 0 (`claude-sonnet-5-5`, 20 GAIA Level-1 validation text-only tasks,
official GAIA scorer), **one budget B = $0.25 per query**, and the **reliable Tavily search
tool** (Phase 0's DuckDuckGo logged 29 failures that confounded Acc@B; Tavily smoke: zero
errors). Reproduce: `python docs/analyze_budget_phase1.py` (reads
`docs/budget_phase1_results.jsonl`, 100 rows = 5 strategies × 20 tasks, task_id + metrics only,
**no GAIA content**).

Strategies (`agentfold/budget/baselines.py`): **fixed-workflow** (one search → one answer),
**ReAct** (adaptive tool loop), **Budget-Aware Prompt** (ReAct told its budget B), **Best-of-N**
(N=3 ReAct samples at B/3 each, majority vote), **Iterative-Verification** (ReAct, then a verifier
call that may revise). The last two are the mechanisms that *spend extra budget* — the ones a
budget-aware planner would allocate.

## Results (Acc@B — real numbers)

| strategy | n | accuracy | 95% CI (bootstrap) | mean cost/task | total |
|---|---|---|---|---|---|
| fixed-workflow | 20 | 0.35 | [0.15, 0.55] | $0.0064 | $0.128 |
| **ReAct** | 20 | **0.90** | [0.75, 1.00] | $0.0320 | $0.640 |
| **Budget-Aware Prompt** | 20 | **0.85** | [0.70, 1.00] | **$0.0298** | $0.596 |
| Best-of-N (N=3) | 20 | 0.85 | [0.70, 1.00] | $0.0743 | $1.487 |
| Iterative-Verification | 20 | 0.70 | [0.50, 0.90] | $0.0384 | $0.768 |

Bootstrap: 5000 resamples, seed 0. **Paired** (same tasks) vs Budget-Aware Prompt:
ReAct **net +1**, Best-of-N **net 0**, Verification **net −3**.

## What the baselines show

**1. The cheapest tool-strategy already captures the gain.** Budget-Aware Prompt (0.85 at
**$0.030/task**) is statistically tied with ReAct (0.90) and Best-of-N (0.85) — all three CIs
overlap almost completely, and on a per-task paired basis Best-of-N is a dead heat (net 0).

**2. Spending more budget does not buy accuracy — and can hurt.**
- **Best-of-N** costs **2.5×** the Budget-Aware Prompt ($0.074 vs $0.030) for **zero** net
  improvement on the same tasks.
- **Iterative-Verification** is **worse** (0.70, net −3): the extra verifier pass sometimes
  rewrites a correct answer into a wrong one. More compute, lower accuracy.

**3. This is consistent with Phase 0.** There, ReAct self-terminated at ~$0.04 and left 83–92% of
a larger budget unused. Phase 1 shows *why that unused budget stayed unused*: the standard ways to
spend it (sampling + voting, verify-and-revise) don't convert to accuracy here. There is no
productive allocation for a planner to find.

## Kill-gate decision

Gate (§B3): *if the Budget-Aware Prompt baseline already captures most of the achievable gain, the
dual-level planner isn't worth building → stop.*

- Budget-Aware Prompt **ties the best strategy** at the **lowest tool-using cost**. ✔ it captures
  the gain.
- The budget-*spending* mechanisms (Best-of-N, Verification) **fail to beat it** (net 0 and −3). ✔
  there is no gain left for a smarter allocator to capture.

**→ STOP. Do not build the dual-level planner (Phases 2–5).** A planner's job is to allocate
budget across agents/modules to raise Acc@B; here, extra budget does not raise Acc@B under any
baseline, so the planner would be optimizing a lever that doesn't move the metric. Per the board,
**this null result is the successful, bankable outcome** of the capped spike — it saves the 4.5–6
month full build.

### The bankable deliverables (ship these)
1. **Headroom audit (Phase 0):** a flat ReAct workflow leaves 83–92% of a $0.25–$0.50 budget
   unused and ignores a larger cap; tools, not budget, are the dominant lever (no-tool flat 0/20).
2. **Baseline verdict (Phase 1):** a one-line "you have $B, spend it wisely" prompt matches
   expensive multi-sample orchestration; Best-of-N and verify-and-revise add cost without accuracy
   (verification subtracts it). On this task set, budget-aware *orchestration* is not worth its
   complexity over a budget-aware *prompt*.

## Caveats (honest limits)

- **n = 20; CIs are wide and overlap.** Treat the ReAct/Budget-Aware/Best-of-N trio as tied, not
  ranked. The decision rests on *Best-of-N and Verification failing to beat the cheap baseline*,
  which is robust (paired net ≤ 0), not on the exact ordering of the top three.
- **GAIA Level-1 may under-stress the budget thesis.** One-pass ReAct already hits ~0.90, leaving
  little variance for extra budget to recover. A harder set (L2/L3, BrowseComp, genuinely
  decomposable multi-agent tasks) could show budget sensitivity this one doesn't. **This finding is
  scoped to GAIA-L1-style tasks** — it is evidence against the planner *for this workload*, and the
  honest next probe (if ever revisited) is a harder, decomposable task set, not more orchestration.
- **The baselines are simple, faithful implementations**, not tuned. A better verifier might stop
  hurting; a cleverer Best-of-N might eke out a point. But the burden was on the fancy mechanisms
  to beat a one-liner, and they didn't.
- **Per-query backstop, not a hard guarantee** (board condition B0): spend is bounded because each
  query's `BudgetedClient(max_usd=B)` trips.

## Provenance

- Strategies: `agentfold/budget/baselines.py`; runner `agentfold/bench/budget_bench.py`; search
  `agentfold/budget/search.py` (Tavily, commit `e8b41b9`).
- A verification bug (the chatty verifier's whole paragraph taken as the answer → an initial 0/20)
  was fixed with `extract_final_answer` (commit `39297c3`) and verification was **re-run live**
  before this doc; the number above (0.70) is post-fix.
- Results: `docs/budget_phase1_results.jsonl` · analysis: `docs/analyze_budget_phase1.py`.
- Full suite green at the gate: 232 passed / 4 skipped, ruff + mypy clean.
