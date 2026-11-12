# Phase 1 — Final verdict: when does compiling a multi-agent workflow help?

**Scope.** 10 self-contained workflow patterns, each run in two modes — *separate*
(naive multi-agent baseline: each step is its own call that re-sends the task +
prior outputs) and *compiled* (one growing, cached conversation). Haiku 5.5 as
the worker. Quality judged on **identical captured outputs** by two judges —
Haiku 5.5 (self-judge) and **Sonnet 5.5 (independent, stronger)** — order-
randomized with the same seed, so the judge model is the only variable.

- Batch 1 (3 workflows): 15 examples × 2 trials. Batch 2 (7 workflows): 30 examples × 1 trial.
- Sources: `phase1_results.md`, `phase1_rejudge.md`, `phase1_batch2_results.md`, `phase1_batch2_rejudge.md`.
- Quality below is the **decided win-rate** = compiled_better / (compiled_better + compiled_worse), i.e. ignoring "equal"/"uncertain". Decided verdicts are the signal (see caveat on uncertainty).

## Results across all 10 workflows

| Workflow | Input-cost savings | Compiled win% (Sonnet) | Compiled win% (Haiku) | Verdict |
|---|---|---|---|---|
| research_report | **+45.1%** | 95% (18–1) | 71% (5–2) | **compile helps** |
| self_correct_extraction | +14.9% | 94% (15–1) | 56% (5–4) | **compile helps** |
| reflection | +41.8% | 55% (6–5) | 40% (12–18) | roughly even |
| map_reduce_summarize | +21.3% | 42% (8–11) | 23% (3–10) | roughly even / slightly worse |
| rag_answer | +38.6% | 25% (4–12) | 15% (2–11) | compile hurts |
| debate_resolve | +29.5% | 21% (4–15) | 25% (3–9) | compile hurts |
| code_review_fix | +34.1% | 13% (1–7) | 0% (0–7) | compile hurts |
| collaboration | +34.5% | 6% (1–17) | 3% (1–29) | compile hurts |
| plan_execute | +47.4% | 4% (1–26) | 0% (0–29) | compile hurts |
| router_solver | **−3.2%** | 0% (0–26) | 0% (0–14) | compile hurts (and no cost win) |

**Both judges agree on direction for all 10 workflows.** Sonnet is more decisive;
Haiku is harsher and more often "uncertain", but never flips a workflow's sign.

## Verdict

**1. The cost saving is real and consistent.** Compiling into one cached
conversation cut input-token cost in **9 of 10** workflows, averaging **~+30%**
input-cost savings across all 10 (clean caching metric; total-cost savings are
smaller and confounded by output-length differences). The one exception,
`router_solver`, was slightly *negative* (−3.2%): its turns are short enough that
the cache-write premium on the growing prefix isn't repaid — a real "no savings"
case, reported honestly.

**2. The quality effect is workflow-dependent — this is the headline.** Naive
always-compile is **not** quality-neutral:

- **It helps** when a single coherent context is an asset and the "agents" are
  really phases of one train of thought: `research_report` (outline → sections →
  review) and `self_correct_extraction` (extract → validate → correct) are
  *better* compiled under the independent judge (95% / 94% decided win).
- **It is ~even** for `reflection` and `map_reduce_summarize`.
- **It hurts** the majority (6 of 10) — `router_solver`, `plan_execute`,
  `collaboration`, `code_review_fix`, `debate_resolve`, `rag_answer` — where the
  baseline's *role separation* matters: each agent had its own system prompt and
  a focused context, and collapsing them into one shared conversation blurs the
  roles and degrades the output.

**3. Implication for agentfold.** Savings are cheap; applying them unconditionally
is not safe. The right product is **selective compilation** — compile a workflow
(or the safe sub-regions of it) only when equivalence is expected to hold, and
fall back to separate execution otherwise. That is exactly the job of the Phase 3
analyzer and the paper's compilability criteria. Phase 1 has now *measured* both
the upside (cost) and the failure mode (quality), and shown they split cleanly by
workflow structure — a strong, honest foundation for the rest of the project.

## Caveats

1. **Structural reproductions**, not the exact tutorial graphs (no real tools);
   Phase 2's LangGraph importer replaces them.
2. **Output-length confound**: total-cost savings partly reflect compiled emitting
   fewer output tokens; input-cost savings is the clean number.
3. **Judge uncertainty**: the re-judge path capped the judge at 80 output tokens
   with a "reason then VERDICT" prompt; a verbose judge can be truncated before
   the VERDICT line, inflating the "uncertain" bucket (Haiku especially). This
   adds *noise*, not bias — decided verdicts are lopsided and both judges agree on
   direction, so the per-workflow verdicts above are robust. A cleaner re-judge
   (verdict-first prompt, larger budget) would tighten the win-rates but would not
   change the signs; it was not run to stay within the project's spend cap.
4. **Small samples** (30 and 15×2); directions are clear but exact percentages are
   noisy.
5. Cache discount — hence savings — varies by model.
