# Phase 1 — Real savings measurement

**Run:** 2026-11-12 19:54 UTC  |  **Provider:** `anthropic`  |  **Total spend:** $0.3931

## Results

| Workflow | Mode | Input tok | Cache read | Output tok | Input $ | Output $ | Total $ | Latency (s) |
|---|---|---|---|---|---|---|---|---|
| rag_answer | separate | 86,084 | 0 | 44,581 | 0.00861 | 0.02229 | 0.03090 | 295.01 |
| rag_answer | compiled | 3,884 | 44,041 | 36,808 | 0.00529 | 0.01840 | 0.02369 | 274.69 |
| router_solver | separate | 43,909 | 0 | 27,036 | 0.00439 | 0.01352 | 0.01791 | 241.61 |
| router_solver | compiled | 20,500 | 5,531 | 20,315 | 0.00453 | 0.01016 | 0.01469 | 222.87 |
| map_reduce_summarize | separate | 77,224 | 0 | 37,856 | 0.00772 | 0.01893 | 0.02665 | 337.43 |
| map_reduce_summarize | compiled | 25,256 | 14,863 | 28,092 | 0.00608 | 0.01405 | 0.02012 | 290.95 |
| self_correct_extraction | separate | 84,859 | 0 | 53,150 | 0.00849 | 0.02657 | 0.03506 | 456.72 |
| self_correct_extraction | compiled | 8,589 | 43,358 | 53,829 | 0.00722 | 0.02691 | 0.03413 | 344.02 |
| research_report | separate | 97,608 | 0 | 43,789 | 0.00976 | 0.02189 | 0.03166 | 351.27 |
| research_report | compiled | 3,524 | 71,197 | 44,508 | 0.00535 | 0.02225 | 0.02761 | 350.41 |
| debate_resolve | separate | 95,053 | 0 | 47,063 | 0.00951 | 0.02353 | 0.03304 | 403.90 |
| debate_resolve | compiled | 12,230 | 35,494 | 40,065 | 0.00670 | 0.02003 | 0.02673 | 347.28 |
| code_review_fix | separate | 103,235 | 0 | 57,242 | 0.01032 | 0.02862 | 0.03894 | 457.26 |
| code_review_fix | compiled | 3,284 | 50,962 | 50,393 | 0.00680 | 0.02520 | 0.03200 | 327.22 |

## Savings (compiled vs separate)

**Input-cost savings** is the clean measure of the caching effect. **Total-cost savings** also reflects any output-token differences between modes, which are a confound (the compiled run can generate more or fewer output tokens than the baseline).

| Workflow | Examples×Trials | Input-cost savings | Total-cost savings | Uncached-input-token savings |
|---|---|---|---|---|
| rag_answer | 30×1 | +38.6% | +23.3% | +95.5% |
| router_solver | 30×1 | -3.2% | +18.0% | +53.3% |
| map_reduce_summarize | 30×1 | +21.3% | +24.5% | +67.3% |
| self_correct_extraction | 30×1 | +14.9% | +2.6% | +89.9% |
| research_report | 30×1 | +45.1% | +12.8% | +96.4% |
| debate_resolve | 30×1 | +29.5% | +19.1% | +87.1% |
| code_review_fix | 30×1 | +34.1% | +17.8% | +96.8% |

## Conclusion

Measured average **input-cost savings** (the caching effect) across 7 workflow(s): **+25.8%** (best: research_report +45.1%; worst: router_solver -3.2%). Average total-cost savings (incl. output differences): +16.9%. Savings come from the compiled single conversation reading its growing prefix from cache; the baseline (separate agents, no cross-call caching) re-sends overlapping context at full input price.


**Honest caveats:** (1) structural reproductions, not the exact tutorial graphs; (2) output-token counts differ between modes, so total-cost savings is partly a non-caching effect — input-cost savings is the clean number; (3) quality is LLM-judged, and when the judge model equals the measured model this is a weak self-judge (a stronger independent judge via --judge-model is better); (4) the cache discount, hence savings, varies by model; (5) results are noisy at small sample sizes. Any case with little/no savings or quality loss is reported above.
