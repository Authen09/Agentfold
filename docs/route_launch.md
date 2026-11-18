# Two ways to cut your agent bill: compile + route

`agentfold` now has two independent, measured levers for cutting LLM cost on agent
workloads — and this write-up is honest about where each one *doesn't* help, because a
cost tool you can't trust is worthless.

## The two levers

1. **Compile** — fold a multi-node LangGraph workflow into one growing, cached
   conversation, so you stop re-paying for the same context on every node. Measured by
   `agentfold bench` (separate vs compiled, input-cost saving) with a regression gate that
   fails if compiling drops quality.
2. **Route** — decide *per query* whether to spend. Run a CHEAP model, and escalate to the
   FULL model only when a cheap self-check is unsure. Measured by `agentfold route`
   (cascade vs always-cheap / always-full / naive / oracle), quality-gated.

They stack: compile cuts the cost of *each* call; route cuts *how many* expensive calls you
make.

## Measured results (real runs, not the paper's claims)

On a 119-item mixed reasoning set (GSM8K + BBH + MMLU-Pro), CHEAP=Haiku, FULL=Sonnet,
graded by an exact-match scorer (`docs/route_results.md`):

| strategy | quality | cost | vs FULL |
|---|---|---|---|
| always-cheap | 0.706 | $0.0050 | — |
| naive length heuristic | 0.773 | $0.0719 | worse quality |
| **cascade router** | **0.882** | **$0.0782** | **26.9% cheaper, same quality** |
| always-full | 0.882 | $0.1070 | baseline |
| oracle (ceiling) | 0.916 | $0.0324 | — |

**The router holds full-model quality for ~73% of the full-model cost**, clearing a quality
gate (≥97% of FULL quality, cheaper than FULL, beats the naive heuristic). Bootstrap 95% CI
on the saving: [15%, 41%] — it excludes zero.

## Where routing did NOT help (the honest part)

- **A naive "long query → big model" heuristic doesn't work.** Length carries almost no
  difficulty signal (0.773 quality vs the cascade's 0.882). Cheap upfront features are not
  enough — you have to actually run cheap and verify.
- **The router over-escalates.** It sends 58% of queries to FULL though the oracle shows only
  21% truly need it, so it captures just ~39% of the theoretically available saving. The win
  is real but it is a floor, not a ceiling.
- **Grading the cheap model's own 0–100 confidence doesn't fix that** (`docs/route_phase8.md`).
  Its self-reported confidence barely separates its right answers (mean 26) from its wrong
  ones (mean 19), so calibrating a threshold on it made the router escalate *more*, not less.
  A better signal (logprobs, a different verifier model, a learned combiner) is open work.
- **A separate budget-aware multi-agent planner was a dead end** (`docs/budget_phase1.md`):
  on the same style of tasks, spending extra budget via best-of-N / verification did not beat
  a one-line "you have $B" prompt. We stopped rather than build it.

## The free audit

Point the audit at a graph and (optionally) a sample of your queries; it reports both
headrooms in one shot:

```bash
agentfold analyze your_module:graph --route-dataset sample.jsonl --provider anthropic
```

- **Compile audit:** is the graph compilable, and what would compiling save?
- **Routing headroom:** on what fraction of your queries does CHEAP already match FULL? That
  fraction is your routing savings potential, before you commit to anything.

Then `agentfold route your_module:graph --dataset sample.jsonl` runs the full cascade
benchmark with the quality gate, so you see the real saving *with the quality beside it* —
never a cost number without a quality number.

## Status

The router is implemented, tested, and packaged (`agentfold route`, v0.2.0). It is a proven
win on this task set; the honest caveats above scope it. Not yet published to PyPI; not yet
validated with external users — that is the next step, not more features.
