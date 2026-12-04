# Worked examples

Ten small, real LangGraph graphs that exercise every `agentfold` verdict, plus a
driver that runs the whole pipeline (analyze → compile → bench) on all of them
**offline** (a `FakeLLM`, no API key, no spend).

```bash
python -m examples.run_examples
```

Analyze or bench any one directly:

```bash
agentfold analyze examples.graphs.plan_execute:graph
agentfold bench   examples.graphs.plan_execute:graph --dataset your_golden.jsonl
```

## The graphs

| Example | Verdict | Why |
|---|---|---|
| `linear` | compilable | outline → draft → review; one model, linear |
| `rag_answer` | compilable | retrieve → answer; one model, linear |
| `plan_execute` | compilable | plan → step → step → synthesize; longest chain, biggest cache win |
| `branching` | partial | static path-map router, but node models are unknown* |
| `dynamic_router` | partial | router has no static path map (targets found by tracing) |
| `reflection_loop` | partial | a real cycle (draft → critique → revise), but node models are unknown* |
| `multi_model` | not compilable | drafter on Haiku, critic on Sonnet (Prop 1: one model) |
| `tool_search` | not compilable | a non-deterministic tool (Prop 1(i)) |
| `fan_out` | not compilable | parallel fan-out (a v0.1 non-goal) |
| `human_review` | not compilable | a human-in-the-loop interrupt |

\* The example node functions don't declare a model in metadata, so the analyzer
reports it as *unknown* rather than assuming one — hence `partial`, not
`compilable`.

## What the driver shows

Compilable graphs report the input-cost saving from compiling (e.g.
`plan_execute` saves most — more steps share a growing cached prefix). Hard
blockers are not benched. Two *partial* graphs (`branching`, `reflection_loop`)
report **“bench skipped”**: their routers read state produced by the original node
*functions*, which the single-conversation simulator replaces with LLM calls — so
it cannot reproduce their routing. That is exactly the Proposition 1(ii) condition
the analyzer flags, made concrete.

> Savings shown here are from the offline `FakeLLM`, which *simulates* prefix
> caching to exercise the pipeline. Real magnitudes come from a live run; see the
> measured Phase 1 numbers in the top-level `README.md`.
