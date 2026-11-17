# agentfold-budget — Phase 0: Headroom Survey

**Status:** complete · **Decision:** PROCEED to Phase 1 (with caveats below)
**Date:** 2026-11-18 · **Real Anthropic spend:** $2.55 (survey) + ~$0.15 (smoke/diagnostic) ≈ **$2.70**

> Phase 0 asks one question (BUDGET_PROJECT.md §B2): **run flat and ReAct workflows at
> several per-query budgets B and record Acc@B — does accuracy rise with B while the budget
> is under-utilized?** That gap (budget granted but not spent) is the headroom a budget-aware
> orchestrator could exploit. Every result is accuracy *with the cost that bought it* (hard
> rule #9); the per-query budget is enforced by `BudgetedClient(max_usd=B)` as the backstop.

## Setup

| | |
|---|---|
| Task set | GAIA Level-1 **validation**, text-only (no attachments) — first **20** of 42, deterministic order |
| Scorer | Official GAIA quasi-exact match (`agentfold/budget/gaia.py`, ported + locked by tests) |
| Model | `claude-sonnet-5-5`, effort=low, thinking off |
| Flat solver | one-shot, **no tools** (`make_flat_solver`) — a floor baseline |
| ReAct solver | smolagents `CodeAgent` + `DuckDuckGoSearchTool`, metered through `BudgetedClient` (`make_react_solver`) |
| Budgets B | flat @ $0.10; ReAct @ **$0.10, $0.25, $0.50** |
| Enforcement | per-query `BudgetedClient(max_usd=B)`; a tripped budget returns a partial answer, never aborts the survey |
| Governance | global self-cap $6.80; logs isolated to a dedicated working dir so test/other runs can't corrupt accounting |

Reproduce the numbers below: `python docs/analyze_budget_phase0.py` (reads
`docs/budget_phase0_results.jsonl`, 80 rows = 4 cells × 20 tasks; task_id + metrics only,
**no GAIA question/answer text is stored or committed** — the dataset terms forbid resharing).

## Results (Acc@B — real numbers)

| cell | n | accuracy | 95% CI (bootstrap) | mean cost | B | budget util | **headroom (unused)** |
|---|---|---|---|---|---|---|---|
| flat (no tools) | 20 | **0.00** (0/20) | [0.00, 0.00] | $0.0036 | $0.10 | 4% | 96% |
| ReAct | 20 | **0.70** (14/20) | [0.50, 0.90] | $0.0436 | $0.10 | 44% | 56% |
| ReAct | 20 | **0.85** (17/20) | [0.70, 1.00] | $0.0414 | $0.25 | 17% | **83%** |
| ReAct | 20 | **0.80** (16/20) | [0.60, 0.95] | $0.0387 | $0.50 | 8% | **92%** |

Bootstrap: 5000 resamples, seed 0, percentile CI.

## What the survey shows

**1. Tools are the dominant lever, not budget.** Flat one-shot with no tools scored **0/20** —
GAIA L1 is retrieval-heavy (word-of-the-day lookups, conference proceedings, niche facts), and a
no-tool model simply can't answer them (and the quasi-exact scorer is unforgiving). Adding a
search tool jumps accuracy to 70–85%. The first-order finding is *capability from tools*, before
any budget question.

**2. The headroom is real and large.** ReAct's **mean spend stays ~$0.040 regardless of the cap**
($0.0436 → $0.0414 → $0.0387). It self-terminates when it thinks it's done and *ignores the extra
budget*: utilization falls **44% → 17% → 8%** as B rises 5×, leaving **83–92% of a $0.25–$0.50
budget on the table**. This is exactly the headroom a budget-aware orchestrator is meant to
reclaim — the bankable Phase-0 deliverable.

**3. But a bigger cap does *not* automatically buy accuracy.** Accuracy goes 0.70 → 0.85 → 0.80;
the three ReAct CIs overlap heavily (n=20), so **the budget levels are statistically
indistinguishable**. Plain ReAct has no mechanism to *spend* more budget, so handing it more just
leaves more unused. Whether anything can convert that unused budget into accuracy is precisely the
Phase-1 question — not something Phase 0 settles.

**4. Much of the per-run variance is a flaky search tool, not the model.** The run logged **29
search failures** (15 timeouts + 14 connection-refused from DuckDuckGo/startpage). Per-task
outcomes churn **both ways** across budgets (.10→.25: +5/−2; .25→.50: +3/−4). Yet **every one of
the 20 tasks was solved at *some* budget (ceiling 20/20)** while no single run exceeds 85% — i.e.
a large slice of the gap is recoverable variance, not hard failure. That is a strong hint that the
unused budget's best use is **retries / self-consistency against a noisy environment** — which a
budget-aware planner could fund.

## Kill-gate decision

Phase-0 gate (§B2): *does accuracy rise with B while the budget is under-utilized? If accuracy is
already flat and budget fully used → stop.*

- Budget is **heavily under-utilized** (83–92% unused at B ≥ $0.25). ✔ headroom exists.
- Accuracy is **not fully saturated** (ceiling 20/20 vs best single run 17/20), and the loss is
  dominated by recoverable tool-noise. ✔ there is accuracy to be reclaimed.
- Accuracy does **not** cleanly rise with a bigger cap under plain ReAct — but that's the point:
  plain ReAct can't use the budget. ⚠ converting headroom → accuracy is unproven.

**→ PROCEED to Phase 1.** The headroom is established and bankable; the open, bankable-either-way
question ("can a Budget-Aware Prompt / Best-of-N / verification actually convert unused budget into
accuracy, and does the simple baseline already capture most of it?") is exactly Phase 1's job. Per
the board, a null Phase-1 result (simple baseline captures the gain → don't build the planner) is a
valid, shippable outcome.

## Caveats (honest limits of this result)

- **n = 20, wide CIs.** Treat accuracies as ±~10–15pp; do not over-read the 0.85 vs 0.80 gap.
- **Flaky search dominates variance.** 29 search failures. **Phase-1 prerequisite:** decide on a
  more reliable search backend (e.g. a keyed Serper/Tavily/Brave) or add retry/variance control,
  or the baseline comparison will be measuring DuckDuckGo's uptime, not the orchestrator.
- **Flat is a no-tool floor**, not a fair workflow baseline; it mainly establishes that tools are
  required. The real baselines (incl. flat *with* tools, Budget-Aware Prompt) are Phase 1.
- **effort=low, thinking off, validation split.** A cost-minimizing config; higher effort or the
  test split would move absolute numbers (not the headroom structure).
- **Per-query backstop, not a hard guarantee.** Cumulative spend is bounded because each query's
  `BudgetedClient(max_usd=B)` trips; sold as best-effort-with-backstop (board condition B0).

## Provenance

- Runner: `agentfold/bench/budget_bench.py` (`run_budget_survey`, `make_flat_solver`,
  `make_react_solver`); adapter `agentfold/budget/smol_model.py`; loader+scorer
  `agentfold/budget/gaia.py`.
- Fix landed before the run: `stop_sequences` threaded through client→provider (commit
  `7866025`) — without it the ReAct agent ran past its code blocks and hit parse failures; a
  3-task live diagnostic went from a parse failure to 3/3 after the fix.
- Results: `docs/budget_phase0_results.jsonl` · analysis: `docs/analyze_budget_phase0.py`.
- Full suite green at the gate: 218 passed / 4 skipped, ruff + mypy clean.
