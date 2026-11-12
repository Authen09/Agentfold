# Phase 1 — Re-judge with independent judge models

**Run:** 2026-11-12 20:04 UTC  |  **Provider:** `anthropic`  |  **Total spend:** $0.5419

Same captured outputs, judged by each model below. Order-randomized with an identical seed across models, so the judge model is the only variable. 'No-loss %' = compiled judged better or equal.

## Judge: `claude-haiku-5-5`

| Workflow | Judged | Compiled better | Equal | Compiled worse | Uncertain | No-loss % |
|---|---|---|---|---|---|---|
| rag_answer | 30 | 2 | 0 | 11 | 17 | 7% |
| router_solver | 30 | 0 | 0 | 14 | 16 | 0% |
| map_reduce_summarize | 30 | 3 | 0 | 10 | 17 | 10% |
| self_correct_extraction | 30 | 5 | 0 | 4 | 21 | 17% |
| research_report | 30 | 5 | 0 | 2 | 23 | 17% |
| debate_resolve | 30 | 3 | 0 | 9 | 18 | 10% |
| code_review_fix | 30 | 0 | 0 | 7 | 23 | 0% |

## Judge: `claude-sonnet-5-5`

| Workflow | Judged | Compiled better | Equal | Compiled worse | Uncertain | No-loss % |
|---|---|---|---|---|---|---|
| rag_answer | 30 | 4 | 0 | 12 | 14 | 13% |
| router_solver | 30 | 0 | 0 | 26 | 4 | 0% |
| map_reduce_summarize | 30 | 8 | 0 | 11 | 11 | 27% |
| self_correct_extraction | 30 | 15 | 0 | 1 | 14 | 50% |
| research_report | 30 | 18 | 0 | 1 | 11 | 60% |
| debate_resolve | 30 | 4 | 0 | 15 | 11 | 13% |
| code_review_fix | 30 | 1 | 0 | 7 | 22 | 3% |

## No-loss % by judge (side by side)

| Workflow | `claude-haiku-5-5` | `claude-sonnet-5-5` |
|---|---|---|
| rag_answer | 7% | 13% |
| router_solver | 0% | 0% |
| map_reduce_summarize | 10% | 27% |
| self_correct_extraction | 17% | 50% |
| research_report | 17% | 60% |
| debate_resolve | 10% | 13% |
| code_review_fix | 0% | 3% |
