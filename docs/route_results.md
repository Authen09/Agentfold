# agentfold-route — Phase 5: Benchmark vs baselines (quality-gated)

**Status:** complete · **Gate: PASSED** — the cascade router holds FULL quality at **26.9% lower cost** and beats the naive heuristic.
**Date:** 2026-11-18 · **Live spend:** $0.118 (119 items × cheap + full + verifier)

> Phase 5 is the real go/no-go (ROUTER_PROJECT.md §6): run the router against all baselines,
> quality-gated. **Done when** the router beats always-FULL on cost *while* holding quality
> within a fixed fraction of FULL (0.97) **and** beats the naive heuristic. Every cost is
> reported with a quality beside it and **net of the router's own overhead** (the verifier's
> tokens are counted; hard rules #2 and #9).

## Setup

Same 119-item mixed reasoning set as Phase 0/1 (`load_mixed({gsm8k:40, bbh:40, mmlu_pro:40},
seed=0)`, GSM8K numeric + BBH mc + MMLU-Pro hard mc), CHEAP=`claude-haiku-5-5`,
FULL=`claude-sonnet-5-5`, deterministic `grade_example` scorer. One live pass measures cheap,
full, and a **verifier-on-cheap** per item; all strategies are derived from those records
(`agentfold/bench/route_bench.py`). The verifier is a cheap self-check (`make_llm_verifier` on
haiku: "is this answer correct? YES/NO"); the cascade escalates to FULL only when it answers NO.

## Results (119 items; cost reported with quality, net of overhead)

| strategy | quality | cost | mean/query | full-rate |
|---|---|---|---|---|
| always-cheap | 0.706 | $0.0050 | $0.00004 | 0% |
| naive-heuristic (len>62w→full) | 0.773 | $0.0719 | $0.00060 | 49% |
| **cascade (router)** | **0.882** | **$0.0782** | $0.00066 | 58% |
| always-full | 0.882 | $0.1070 | $0.00090 | 100% |
| oracle (ceiling) | 0.916 | $0.0324 | $0.00027 | 21% |

**Bootstrap 95% CI** (5000 resamples, seed 0): cascade quality [0.824, 0.941], full quality
[0.824, 0.933] (indistinguishable), **cost saving [15.0%, 40.8%]** (excludes 0).

## Gate verdict — PASSED

| condition | result |
|---|---|
| holds quality ≥ 0.97 × FULL (0.856) | ✅ cascade 0.882 (= FULL exactly) |
| cheaper than always-FULL | ✅ $0.078 < $0.107 → **26.9% cheaper** |
| beats the naive heuristic | ✅ 0.882 vs 0.773 quality at comparable cost |

**The cascade router delivers full-model quality for ~73% of the full-model cost**, and does so
*honestly*: the saving's CI excludes zero, quality is measured by the same scorer as the
baselines, and the verifier's tokens are included in the cascade's cost. The naive length
heuristic — the thing a learned router had to beat — lands far below (0.773), confirming Phase 1's
finding that cheap upfront features don't capture the savings; the cascade's run-cheap-then-verify
signal does.

## Honest limits (where the win stops)

- **The verifier over-escalates.** It sends 58% of queries to FULL, but the oracle shows only
  **21%** genuinely need it. So the cascade captures just **38.5% of the oracle's available
  saving** ($0.078 vs the oracle's $0.032). A better-calibrated verifier is the single biggest
  lever left — it could push cost toward the oracle while keeping quality. That is exactly the
  Phase 8 closed-loop work (recalibrate the verifier from logged escalations), now justified.
- **Quality matches FULL because escalation is aggressive, not because the verifier is precise.**
  It catches ~all the needs-FULL cases by also escalating many it didn't need to. The win is real
  (full quality, 27% cheaper) but it is the *floor* of what a sharper verifier could do.
- **n = 119, single trial.** CIs are wide; the decision rests on the saving excluding zero and
  the cascade matching FULL quality, both robust, not on the exact 26.9%.
- **Scoped to this mixed QA set** with the "final answer only" prompt (same as Phase 0/1). A
  different workload or prompt would move absolute numbers.

## What shipped

- The router works end-to-end and **beats both trivial baselines at a fixed quality bar** — the
  core promise of ROUTER_PROJECT.md §1. Pitch: *full-model quality at ~¾ the cost, automatically.*
- `docs/route_results.jsonl` stores per-item correctness, cost, **and raw answers**, so the
  benchmark is re-gradeable offline — this also closes the Phase-1 artifact's self-validation gap.

## Provenance

- Harness `agentfold/bench/route_bench.py` (commit `ee5de15`); tiers/policy/features/verifier
  `agentfold/route/*` (Phases 2–3, commits `47dea99`, `cd8b6e7`).
- Results `docs/route_results.jsonl` (119 rows, with answers) · reproducer
  `docs/analyze_route_results.py` (table + bootstrap CIs from the artifact).
- Offline suite green at the gate: 251 passed / 4 skipped, ruff + mypy clean.

## Next (each needs its own go-ahead)

- **Phase 4** (optional, skipped to get here): a predict-then-route classifier — likely a dead end
  given Phase 1 + the naive result, unless it reuses the cascade's verifier signal.
- **Phase 8** (now justified): calibrate the verifier from logged escalations to cut the
  over-escalation and chase the oracle's larger saving.
- **Phase 6**: `agentfold route` CLI + README section (compile-saving and route-saving stacked).
