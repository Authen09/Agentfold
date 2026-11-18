# agentfold

Compile a [LangGraph](https://github.com/langchain-ai/langgraph) multi-agent
workflow into a **single cached conversation** — when it is provably safe — so a
provider's prompt cache is reused across steps instead of re-sending overlapping
context to separate agent calls. The free hook is `analyze`: run it on your graph
and see whether it can be compiled and what it would cost.

> **Status: pre-alpha (engine complete, phases 2–5).** Savings are real but
> **workflow-dependent** — compiling helps some workflows and *hurts* others.
> `agentfold` measures both and compiles only where it's safe. Numbers below are
> measured, not promised. See `PROJECT.md` for the full plan.

## Idea in one line

Many multi-agent workflows are, under the right conditions, equivalent to one LLM
conversation that plays each agent's role in turn. Collapsing them lets the
provider cache the shared prefix. This is the Section 3.2 "single-LLM simulator"
from *Rethinking the Value of Multi-Agent Workflow: A Strong Single Agent
Baseline* (ICLR 2026 submission) — not the paper's OneFlow workflow *designer*.

Compilation is faithful only when (Proposition 1):

1. tools are deterministic given their inputs,
2. routing depends only on visible history + tool outputs,
3. decoding is deterministic or shares randomness, and
4. every agent uses the **same** base model.

`agentfold` detects these conditions and refuses — or falls back per node — when
they don't hold.

## Measured results (Phase 1)

Ten workflow patterns, each run **separate** (naive multi-agent) vs **compiled**
(one cached conversation) on Haiku 5.5, quality judged on identical captured
outputs by an independent Sonnet 5.5 judge over 30 examples each. Full method and
caveats in [`docs/phase1_final_verdict.md`](docs/phase1_final_verdict.md).

| Workflow | Input-cost saved | Compiled no-loss (Sonnet judge) | Verdict |
|---|---|---|---|
| research_report | **+45%** | 83% | ✅ compile helps |
| self_correct_extraction | +15% | 70% | ✅ compile helps |
| reflection | +42% | 60% | ✅ compile helps |
| debate_resolve | +30% | 33% | ➖ mixed |
| rag_answer | +39% | 27% | ➖ leans worse |
| map_reduce_summarize | +21% | 27% | ➖ leans worse |
| code_review_fix | +34% | 13% | ❌ compile hurts |
| plan_execute | +47% | 7% | ❌ compile hurts |
| collaboration | +35% | 7% | ❌ compile hurts |
| router_solver | **−3%** | 0% | ❌ hurts (and no cost win) |

**Takeaway.** Compiling cut input-token cost in 9 of 10 workflows (~30% on
average), but applying it *unconditionally* degrades quality on most of them. The
right product is **selective compilation**: compile a workflow (or its safe
regions) only when equivalence is expected to hold, and fall back otherwise —
which is what `analyze` decides and `bench` verifies.

## Install

```bash
pip install -e ".[dev]"          # from a clone; adds dev tools + the LangGraph extra
```

## CLI

```bash
# Will this graph compile? Reasons mapped to Proposition 1, plus a cost section.
agentfold analyze examples.graphs.plan_execute:graph

# Measure separate vs compiled on your golden set (JSONL of {"input": ...}).
# Exits non-zero if the regression gate fails (compiling dropped quality).
agentfold bench examples.graphs.linear:graph --dataset golden.jsonl \
    --metric exact --max-quality-drop 0.05

# Both levers at once: compile-saving AND route-saving on one QA set
# (JSONL of {"question", "answer", "kind"} where kind is mc|numeric|text).
agentfold route examples.graphs.linear:graph --dataset qa.jsonl \
    --cheap-model claude-haiku-5-5 --full-model claude-sonnet-5-5 --provider anthropic
```

`analyze` prints `compilable` / `partial` / `not_compilable` with the implicated
nodes (the ones that would fall back), and a configurable price table. `bench`
reports quality, tokens, USD, and latency for both modes plus the input-cost
saving, and enforces a regression gate. Both emit `--json`.

## Two ways to cut the bill: compile + route

Two independent levers stack:

- **Compile** — fold a multi-node workflow into one cached conversation; stop re-paying
  for repeated context (the input-cost saving `bench` measures).
- **Route** — per query, run a CHEAP model and escalate to the FULL model only when a
  verifier is unsure; stop burning the big model on the easy 70–80%.

`agentfold route` reports both on one dataset. On a 119-item mixed reasoning set the
cascade router held **full-model quality at 26.9% lower cost** and beat a naive
length heuristic (`docs/route_results.md`); it clears a quality gate (≥97% of FULL
quality, cheaper than FULL, beats naive) and is honest about where it stops (the
verifier over-escalates, leaving most of the oracle's ceiling on the table).

## Worked examples

Ten sample graphs spanning every verdict, with a one-command driver:

```bash
python -m examples.run_examples
```

See [`examples/README.md`](examples/README.md) for the full list.

## How it works

```
LangGraph graph ──importers.langgraph──▶ IR (Workflow) ──analyze──▶ verdict + fallbacks
                                               │
                                            compile
                                               ▼
                                      SingleAgentRunner  ──bench──▶ separate vs compiled
```

- **IR + importer** (`agentfold/ir.py`, `importers/langgraph.py`): reads the real
  graph; refuses what it can't represent (fan-out/fan-in, subgraphs, conditional
  entry, typed `Command`) with a clear message rather than guessing.
- **Analyzer** (`agentfold/analyze.py`): maps the graph to Proposition 1 and
  reports every blocker/risk, not just the first.
- **Compiler + runtime** (`agentfold/compile.py`, `runtime.py`): one append-only,
  cache-friendly transcript; original routers applied to the visible state;
  uncompilable nodes run as separate calls merged back in.
- **Eval harness** (`agentfold/bench/`): separate vs compiled over a golden set,
  with a regression gate.

## Limitations (honest)

- The compiled runtime reproduces a graph's routing only when routing reads the
  **visible history / input**, not private state the original node *functions*
  computed — exactly Proposition 1(ii). The analyzer flags these; the runtime
  falls back on them.
- Node `system_prompt`s are read from `add_node(metadata=...)`; a model id bound
  inside node code is recovered best-effort, but prompts bound in code are not.
- v0.1 non-goals: parallel branches, multi-model workflows, human-in-the-loop,
  CrewAI (all detected and refused).

## Cost safety

Every LLM call goes through `agentfold.llm.client`, which logs
input/cached/output tokens and USD to `runs/*.jsonl` and enforces
`AGENTFOLD_MAX_USD` (default 5.00). API keys are read from environment variables
only — never committed.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check . && mypy agentfold && pytest     # unit tests use a FakeLLM (offline)
pytest --live                                # also runs real-provider tests (costs money)
```

## License

[Apache-2.0](LICENSE).
