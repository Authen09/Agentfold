# Phase 1 — Re-judge with independent judge models

**Run:** 2026-11-12 21:23 UTC  |  **Provider:** `anthropic`  |  **Total spend:** $0.6156

Same captured outputs, judged by each model below. Order-randomized with an identical seed across models, so the judge model is the only variable. 'No-loss %' = compiled judged better or equal.

## Judge: `claude-haiku-5-5`

| Workflow | Judged | Compiled better | Equal | Compiled worse | Uncertain | No-loss % |
|---|---|---|---|---|---|---|
| reflection | 30 | 11 | 0 | 19 | 0 | 37% |
| collaboration | 30 | 1 | 0 | 29 | 0 | 3% |
| plan_execute | 30 | 1 | 0 | 29 | 0 | 3% |
| rag_answer | 30 | 8 | 0 | 22 | 0 | 27% |
| router_solver | 30 | 1 | 0 | 29 | 0 | 3% |
| map_reduce_summarize | 30 | 5 | 0 | 25 | 0 | 17% |
| self_correct_extraction | 30 | 10 | 0 | 20 | 0 | 33% |
| research_report | 30 | 16 | 0 | 14 | 0 | 53% |
| debate_resolve | 30 | 12 | 3 | 15 | 0 | 50% |
| code_review_fix | 30 | 2 | 0 | 28 | 0 | 7% |

## Judge: `claude-sonnet-5-5`

| Workflow | Judged | Compiled better | Equal | Compiled worse | Uncertain | No-loss % |
|---|---|---|---|---|---|---|
| reflection | 30 | 18 | 0 | 12 | 0 | 60% |
| collaboration | 30 | 2 | 0 | 28 | 0 | 7% |
| plan_execute | 30 | 1 | 1 | 28 | 0 | 7% |
| rag_answer | 30 | 8 | 0 | 22 | 0 | 27% |
| router_solver | 30 | 0 | 0 | 30 | 0 | 0% |
| map_reduce_summarize | 30 | 8 | 0 | 22 | 0 | 27% |
| self_correct_extraction | 30 | 21 | 0 | 9 | 0 | 70% |
| research_report | 30 | 25 | 0 | 5 | 0 | 83% |
| debate_resolve | 30 | 10 | 0 | 20 | 0 | 33% |
| code_review_fix | 30 | 4 | 0 | 26 | 0 | 13% |

## No-loss % by judge (side by side)

| Workflow | `claude-haiku-5-5` | `claude-sonnet-5-5` |
|---|---|---|
| reflection | 37% | 60% |
| collaboration | 3% | 7% |
| plan_execute | 3% | 7% |
| rag_answer | 27% | 27% |
| router_solver | 3% | 0% |
| map_reduce_summarize | 17% | 27% |
| self_correct_extraction | 33% | 70% |
| research_report | 53% | 83% |
| debate_resolve | 50% | 33% |
| code_review_fix | 7% | 13% |
