# Phase 1 — Re-judge with independent judge models

**Run:** 2026-11-12 17:42 UTC  |  **Provider:** `anthropic`  |  **Total spend:** $0.1516

Same captured outputs, judged by each model below. Order-randomized with an identical seed across models, so the judge model is the only variable. 'No-loss %' = compiled judged better or equal.

## Judge: `claude-haiku-5-5`

| Workflow | Judged | Compiled better | Equal | Compiled worse | Uncertain | No-loss % |
|---|---|---|---|---|---|---|
| reflection | 30 | 12 | 0 | 18 | 0 | 40% |
| collaboration | 30 | 1 | 0 | 29 | 0 | 3% |
| plan_execute | 30 | 0 | 1 | 29 | 0 | 3% |

## Judge: `claude-sonnet-5-5`

| Workflow | Judged | Compiled better | Equal | Compiled worse | Uncertain | No-loss % |
|---|---|---|---|---|---|---|
| reflection | 30 | 6 | 0 | 5 | 19 | 20% |
| collaboration | 30 | 1 | 0 | 17 | 12 | 3% |
| plan_execute | 30 | 1 | 1 | 26 | 2 | 7% |

## No-loss % by judge (side by side)

| Workflow | `claude-haiku-5-5` | `claude-sonnet-5-5` |
|---|---|---|
| reflection | 40% | 20% |
| collaboration | 3% | 3% |
| plan_execute | 3% | 7% |
