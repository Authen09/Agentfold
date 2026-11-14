# agentfold — launch write-up

> Placeholders to fill before publishing: `<repo-url>`, `<contact-email>`,
> `<audit-link>`. Numbers below are measured (Phase 1), not projected.

## The one-liner

**agentfold compiles a LangGraph multi-agent workflow into one cached
conversation — when it's provably safe — so you stop paying to re-send the same
context to every agent.** The free hook: run `agentfold analyze` on your graph and
see whether it can be compiled and what it would cost.

## The problem

A multi-agent workflow usually runs each agent as its own LLM call that re-sends
the task plus everyone's prior output. The overlapping context is paid for again
and again at full price. A single growing conversation, by contrast, lets the
provider serve that shared prefix from its prompt cache.

The research basis is the Section 3.2 "single-LLM simulator" from *Rethinking the
Value of Multi-Agent Workflow: A Strong Single Agent Baseline* (ICLR 2026
submission). We implement that simulator as a compiler — not the paper's OneFlow
workflow *designer*.

## What we measured (and it's not all good news)

Ten workflow patterns, each run **separate** (naive multi-agent) vs **compiled**
(one cached conversation) on Claude Haiku 5.5, quality judged on identical
captured outputs by an independent Claude Sonnet 5.5 judge over 30 examples each.
Method and caveats: [`phase1_final_verdict.md`](phase1_final_verdict.md).

| Workflow | Input-cost saved | Compiled no-loss (Sonnet) | Verdict |
|---|---|---|---|
| research_report | +45% | 83% | ✅ helps |
| self_correct_extraction | +15% | 70% | ✅ helps |
| reflection | +42% | 60% | ✅ helps |
| debate_resolve | +30% | 33% | ➖ mixed |
| rag_answer | +39% | 27% | ➖ leans worse |
| map_reduce_summarize | +21% | 27% | ➖ leans worse |
| code_review_fix | +34% | 13% | ❌ hurts |
| plan_execute | +47% | 7% | ❌ hurts |
| collaboration | +35% | 7% | ❌ hurts |
| router_solver | −3% | 0% | ❌ hurts (no cost win) |

**The honest headline:** compiling cut input-token cost in 9 of 10 workflows
(~30% average), **but applying it unconditionally degraded quality on most of
them.** It helps when the "agents" are really phases of one train of thought
(outline → draft → review); it hurts when each agent's separate role and focused
context is the point (code-review-then-fix, plan-then-execute, role-played
collaboration). One workflow had *no* cost win at all.

We're publishing the losses because the whole value proposition depends on *not*
compiling the cases where it backfires.

## The product: selective compilation

1. **`analyze`** — maps your graph to the paper's Proposition 1 (one model,
   deterministic tools, routing on visible state, deterministic decoding) and
   returns `compilable` / `partial` / `not_compilable` with the exact nodes that
   would need to fall back, plus a cost estimate from a configurable price table.
2. **`compile`** — folds the safe nodes into one cached conversation and runs the
   rest as separate calls. No silent quality loss on the unsafe parts.
3. **`bench`** — runs separate vs compiled on your golden set and **fails a
   regression gate** if compiling drops quality beyond your threshold. You never
   ship a compile you didn't verify.

Every call is budget-capped and logged (tokens + USD); nothing is estimated that
can be measured.

## Free offer: the analyze audit

Point `agentfold analyze` at your workflow and we'll tell you — free — whether it
can be compiled, which parts are safe, and the measured cost picture. No code
leaves your machine for the analysis.

→ Request an audit: `<audit-link>` · `<contact-email>`
→ Code & docs: `<repo-url>`

## Honest limitations

- The compiled runtime reproduces routing only when routing reads visible
  history/input, not private state the original node *functions* computed
  (Proposition 1(ii)); the analyzer flags these and the runtime falls back.
- Savings magnitudes depend on the model's cache discount and your prompt sizes.
- Multi-model, parallel, and human-in-the-loop graphs are detected and refused in
  v0.1. CrewAI (sequential) import is supported; hierarchical is not yet.
