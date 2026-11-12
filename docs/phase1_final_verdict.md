# Phase 1 — Final verdict: when does compiling a multi-agent workflow help?

**Scope.** 10 self-contained workflow patterns, each run in two modes — *separate*
(naive multi-agent baseline: each step is its own call that re-sends the task +
prior outputs) and *compiled* (one growing, cached conversation). Haiku 5.5 as
the worker. Quality judged on **identical captured outputs** by two judges —
Haiku 5.5 (self-judge) and **Sonnet 5.5 (independent, stronger)** — order-
randomized with the same seed, so the judge model is the only variable.

- Batch 1 (3 workflows): 15 examples × 2 trials. Batch 2 (7 workflows): 30 examples × 1 trial.
- Final re-judge used a **verdict-first** judge prompt (the verdict precedes any
  reasoning), which eliminated the earlier truncation-driven "uncertain" bucket
  entirely: **0 uncertain across all 10 workflows for both judges** (300 outputs each).
- Sources: `phase1_results.md`, `phase1_batch2_results.md` (cost); `phase1_final_rejudge.md` (clean quality).
- "No-loss %" = share of examples where compiled was judged **better or equal**
  (with ~0 equal here, this is effectively the compiled-wins rate out of 30).

## Results across all 10 workflows

| Workflow | Input-cost savings | No-loss % (Sonnet) | No-loss % (Haiku) | Verdict |
|---|---|---|---|---|
| research_report | **+45.1%** | **83%** (25–5) | 53% (16–14) | ✅ compile helps |
| self_correct_extraction | +14.9% | **70%** (21–9) | 33% (10–20) | ✅ compile helps |
| reflection | +41.8% | **60%** (18–12) | 37% (11–19) | ✅ compile helps (Sonnet) |
| debate_resolve | +29.5% | 33% (10–20) | 50% (12–15, 3 eq) | ➖ mixed |
| rag_answer | +38.6% | 27% (8–22) | 27% (8–22) | ➖ leans worse |
| map_reduce_summarize | +21.3% | 27% (8–22) | 17% (5–25) | ➖ leans worse |
| code_review_fix | +34.1% | 13% (4–26) | 7% (2–28) | ❌ compile hurts |
| plan_execute | +47.4% | 7% (1–28, 1 eq) | 3% (1–29) | ❌ compile hurts |
| collaboration | +34.5% | 7% (2–28) | 3% (1–29) | ❌ compile hurts |
| router_solver | **−3.2%** | 0% (0–30) | 3% (1–29) | ❌ compile hurts (and no cost win) |

Average no-loss %: **Sonnet 32.7%**, **Haiku 23.3%**.

## Verdict

**1. The cost saving is real and consistent.** Compiling into one cached
conversation cut input-token cost in **9 of 10** workflows, averaging **~+30%**
input-cost savings (clean caching metric; total-cost savings are smaller and
confounded by output-length differences). The one exception, `router_solver`, was
slightly *negative* (−3.2%): its turns are short enough that the cache-write
premium on the growing prefix isn't repaid — a real "no savings" case.

**2. The quality effect is workflow-dependent — this is the headline.** Naive
always-compile is **not** quality-neutral:

- **It helps** when the "agents" are really phases of one train of thought, where a
  single coherent context is an asset: `research_report` (outline → sections →
  review), `self_correct_extraction` (extract → validate → correct), and
  `reflection` (draft → critique → revise) are *better* compiled under the
  independent judge (83% / 70% / 60% no-loss).
- **It is mixed-to-slightly-worse** for `debate_resolve`, `rag_answer`, and
  `map_reduce_summarize` (~27–33%).
- **It hurts** clearly for `code_review_fix`, `plan_execute`, `collaboration`, and
  `router_solver` (≤13%), where the baseline's *role separation* matters — each
  agent had its own system prompt and a focused context, and collapsing them into
  one shared conversation blurs the roles and degrades the output.

**3. The two judges agree on direction but differ in strictness.** For every clear
"hurts" workflow both judges agree (≤13% each). They diverge on the "helps" cases:
Haiku (grading its own model's output) is systematically harsher than Sonnet —
e.g. `self_correct_extraction` 33% (Haiku) vs 70% (Sonnet), `research_report` 53%
vs 83%. This is the expected self-judge weakness; the independent Sonnet judge is
the more reliable signal, and it rates three workflows as net better compiled.

**4. Implication for agentfold.** Savings are cheap; applying them unconditionally
is not safe — it degrades quality on most of these workflows. The right product is
**selective compilation**: compile a workflow (or the safe sub-regions of it) only
when equivalence is expected to hold, and fall back to separate execution
otherwise. That is exactly the job of the Phase 3 analyzer and the paper's
compilability criteria. Phase 1 has now *measured* both the upside (cost) and the
failure mode (quality), and shown they split cleanly by workflow structure.

## Caveats

1. **Structural reproductions**, not the exact tutorial graphs (no real tools);
   Phase 2's LangGraph importer replaces them.
2. **Output-length confound**: total-cost savings partly reflect compiled emitting
   fewer output tokens; input-cost savings is the clean number.
3. **Self-judge**: Haiku judging Haiku is weak; the independent Sonnet judge is
   preferred. (The earlier "uncertain" problem from a truncated judge is fully
   resolved here — 0 uncertain with the verdict-first prompt.)
4. **Small samples** (30 per workflow, batch 1 as 15×2); directions are clear but
   exact percentages remain somewhat noisy.
5. Cache discount — hence savings — varies by model.
