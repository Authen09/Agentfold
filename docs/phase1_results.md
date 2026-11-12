# Phase 1 — Real savings measurement

**Run:** 2026-11-12 16:20 UTC  |  **Provider:** `anthropic`  |  **Total spend:** $0.1779

## Results

| Workflow | Mode | Input tok | Cache read | Output tok | Input $ | Output $ | Total $ | Latency (s) |
|---|---|---|---|---|---|---|---|---|
| reflection | separate | 134,824 | 0 | 60,076 | 0.01348 | 0.03004 | 0.04352 | 481.70 |
| reflection | compiled | 15,005 | 62,066 | 49,929 | 0.00784 | 0.02496 | 0.03281 | 425.63 |
| collaboration | separate | 69,699 | 0 | 33,619 | 0.00697 | 0.01681 | 0.02378 | 301.54 |
| collaboration | compiled | 8,292 | 32,743 | 27,341 | 0.00457 | 0.01367 | 0.01824 | 266.73 |
| plan_execute | separate | 99,845 | 0 | 40,126 | 0.00998 | 0.02006 | 0.03005 | 332.30 |
| plan_execute | compiled | 4,115 | 68,936 | 34,415 | 0.00525 | 0.01721 | 0.02245 | 319.57 |

## Savings (compiled vs separate)

**Input-cost savings** is the clean measure of the caching effect. **Total-cost savings** also reflects any output-token differences between modes, which are a confound (the compiled run can generate more or fewer output tokens than the baseline).

| Workflow | Examples×Trials | Input-cost savings | Total-cost savings | Uncached-input-token savings |
|---|---|---|---|---|
| reflection | 15×2 | +41.8% | +24.6% | +88.9% |
| collaboration | 15×2 | +34.5% | +23.3% | +88.1% |
| plan_execute | 15×2 | +47.4% | +25.3% | +95.9% |

## Quality (compiled vs baseline, LLM-judged)

Order-randomized per example to avoid position bias. 'No-quality-loss' = compiled judged better or equal.

| Workflow | Judged | Compiled better | Equal | Compiled worse | Uncertain | No-loss % |
|---|---|---|---|---|---|---|
| reflection | 30 | 17 | 0 | 13 | 0 | 57% |
| collaboration | 30 | 1 | 0 | 29 | 0 | 3% |
| plan_execute | 30 | 4 | 0 | 26 | 0 | 13% |

## Conclusion

Measured average **input-cost savings** (the caching effect) across 3 workflow(s): **+41.2%** (best: plan_execute +47.4%; worst: collaboration +34.5%). Average total-cost savings (incl. output differences): +24.4%. Savings come from the compiled single conversation reading its growing prefix from cache; the baseline (separate agents, no cross-call caching) re-sends overlapping context at full input price.


**Quality:** across 3 judged workflow(s), compiled showed no quality loss in 24% of examples (68 judged worse than baseline). See the Quality table.


**Honest caveats:** (1) structural reproductions, not the exact tutorial graphs; (2) output-token counts differ between modes, so total-cost savings is partly a non-caching effect — input-cost savings is the clean number; (3) quality is LLM-judged, and when the judge model equals the measured model this is a weak self-judge (a stronger independent judge via --judge-model is better); (4) the cache discount, hence savings, varies by model; (5) results are noisy at small sample sizes. Any case with little/no savings or quality loss is reported above.

## Follow-up: independent re-judge (does the quality drop survive a stronger judge?)

The inline quality numbers above were Haiku judging Haiku — a weak self-judge. To test whether the apparent quality drop was a self-judge/length artifact or real, the *same* captured outputs were re-judged with an independent, stronger model (Sonnet 5.5) alongside Haiku, same randomization seed (so the judge model is the only variable). Full table: `docs/phase1_rejudge.md`.

| Workflow | No-loss %, Haiku judge | No-loss %, Sonnet judge |
|---|---|---|
| reflection | 40% | 20% (but 19/30 "uncertain" — see note) |
| collaboration | 3% | 3% |
| plan_execute | 3% | 7% |

**Verdict: the quality drop is real, not a self-judge artifact.** A stronger independent judge does **not** reverse it — compiled is still judged worse in the large majority of decided cases, decisively so for `collaboration` (Sonnet: 1 better / 17 worse) and `plan_execute` (1 better / 1 equal / 26 worse). `reflection` is the one ambiguous case: among Sonnet's *decided* verdicts it is roughly even (6 better / 5 worse), with many "uncertain".

Note on Sonnet "uncertain": the judge's `max_tokens` was 16, which can truncate a verbose model before it commits to one of FIRST/SECOND/EQUAL, inflating the uncertain count; Sonnet's *decided* verdicts are the signal.

**What this means for agentfold.** Naive compilation — collapsing several role-specialized agents (each with its own system prompt in the baseline) into one shared conversation — reliably cuts input cost (~+41%) but degrades output quality on 2 of 3 of these workflows. This is the central motivation for the rest of the project: the analyzer (Phase 3) must decide *when* compilation is safe rather than always compiling. The savings are real; applying them unconditionally is not safe. Equivalence, not just cheapness, is the bar.
