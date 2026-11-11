# Phase 0 — Feasibility survey

**Question this phase must answer (PROJECT.md):** of real public LangGraph
workflows, what fraction satisfy Proposition 1's conditions and could be
compiled into a single cached conversation? **Decision gate: if under ~25% are
compilable, stop and rethink scope.**

**Date:** 2026-11-11
**Sample:** 26 LangGraph workflows — 21 official `langchain-ai/langgraph`
tutorial examples + 5 community repositories. Raw per-workflow data in
[`survey.csv`](./survey.csv).

> **Honesty note.** Classifications come from *static inspection* of each
> workflow's source (notebook/`.py`), using grep signals (`add_node`,
> `add_conditional_edges`, `Send`, `interrupt*`, model identifiers, tool
> imports) plus knowledge of each documented pattern — **not** from executing
> the graphs. The two attributes with the most judgment are *distinct models*
> (notebooks often show alternative model options that are not all wired in at
> once — counted as 1 unless different base models are genuinely assigned to
> different nodes or used as a fallback chain) and *side-effect centrality*. A
> Phase 3 analyzer reading the actual graph-construction code would firm these
> up. Community labels from awesome-lists were **discarded** and re-derived from
> cloned source — e.g. `virattt/ai-hedge-fund`, listed as a LangGraph
> multi-agent project, has **no LangGraph code on `main`** and was dropped.

## Compilability rule used

A workflow is scored against Proposition 1 (faithful single-conversation
simulation) within agentfold v0.1 scope:

- **compilable** — all of: (i) one base model across all agents; (ii) no
  parallel fan-out; (iii) no human-in-the-loop node; (iv) all tools
  deterministic given inputs and free of external side effects; routing depends
  only on the visible transcript.
- **partial** — single model, no human-in-loop, but one or a few *localized*
  nodes break a condition (a non-deterministic read tool such as web search, or
  a side-effecting tool). The compiler caches the LLM reasoning turns and
  **falls back to a separate call per offending node** (the behavior PROJECT.md
  §6 Phase 4 specifies).
- **not** — a *structural* blocker the simulator cannot honor: multiple base
  models, pervasive parallel fan-out, core human-in-the-loop, or side-effecting
  tools that are the point of the workflow.

Note: **conditional routing is not a blocker** — 25/26 workflows use it, and in
all of them the router reads the visible history/tool outputs, which Proposition
1 explicitly allows.

## Results

| Verdict | Count | Share |
|---|---|---|
| **compilable** (clean) | 6 | **23.1%** |
| **partial** (compile + per-node fallback) | 10 | 38.5% |
| **not** (structural blocker) | 10 | 38.5% |
| compilable **or** partial | 16 | **61.5%** |
| single base model (any verdict) | 21 | 80.8% |

**Cleanly compilable (6):** `reflection`, `self-discover`, `self_rag`,
`agent-simulation-evaluation`, `information-gather-prompting`, `tnt-llm`. These
are single-model reasoning loops or deterministic-retrieval RAG with no tools or
only a fixed vector store — exactly the paper's §3.2 pattern.

### Blocker frequency (why the other 20 fail or degrade)

| Blocker | # workflows | Makes it |
|---|---|---|
| Side-effecting tools (code exec, browser, DB/booking writes, media gen) | 11 | partial *or* not |
| Non-deterministic read tools (web search) | ~9 | usually partial |
| Parallel fan-out (`Send`, MCTS, task DAG, agent network) | 6 | not |
| Multiple base models (per-role selection or provider fallback) | 5 | not |
| Human-in-the-loop (`interrupt`) | 3 | not |

The two **hard** (structural) blockers are **parallel fan-out (6)** and
**multi-model (5)**. Side-effecting and non-deterministic tools are the most
common issue but are mostly *localized* and fall back per node.

### The clearest signal: tutorials vs. production

The cleanly-compilable cases are almost all **official tutorial reasoning
patterns**. Every **community/production** system sampled
(`open_deep_research`, `enterprise-deep-research`, `SRAgent`) lands in **not** —
each hits *multiple* structural blockers at once (multi-model **and** parallel
**and** sometimes human-in-loop). The lone community workflow that stays
single-model and linear is `langtalks/swe-agent` (partial). **Real-world
multi-agent systems trend toward exactly the constructs the simulator cannot
collapse.**

## Conclusion (honest)

- **Cleanly compilable = 23.1%, which is *below* the ~25% gate.** Taken at face
  value, PROJECT.md's rule says **stop and rethink scope**.
- But that number understates the addressable surface. **61.5%** are
  single-model workflows compilable *with per-node fallback* — the product's own
  documented mode — and **80.8%** are single-model overall. For those, the
  cacheable fraction is the LLM reasoning turns; the fallback nodes are tool
  calls that a multi-agent setup pays for anyway.
- The real question Phase 0 cannot answer is **whether partial compilation
  actually saves money.** Compilability is necessary but not sufficient —
  PROJECT.md is right that savings must be *measured*. A workflow can be
  "compilable" and still save ~0% (as the source paper found on some tasks), or
  be only "partial" yet save a lot if the reasoning turns dominate token cost.

### Recommendation for the decision gate (human call)

**Proceed to Phase 1, but narrow the beachhead and change the headline metric.**

1. **Reframe the target** from "fully compilable graphs" to **"single-model
   workflows with a high cacheable-reasoning fraction."** That population is
   ~62–81% here, not 23%, and it is the honest addressable market.
2. **Pick Phase 1's 3 workflows from the clean-compilable set** where savings
   are plausible and measurable: `self_rag` (deterministic, multi-turn grading),
   `reflection` / `agent-simulation-evaluation` (pure reasoning loops), and one
   **partial** single-model multi-agent case (`multi-agent-collaboration` or
   `swe-agent`) to measure the fallback path honestly.
3. **Treat the hard blockers as explicit `analyze` verdicts, not failures** —
   multi-model and parallel fan-out are common and should produce a clear
   "not compilable, here's why" with the Proposition 1 reason, which is itself
   the free-audit value proposition.
4. If Phase 1 shows **<~10% real savings** on the clean single-model cases,
   *that* is the true kill signal — more than the 23% compilability number.

**Blocking question for the human before Phase 1:** accept the reframed metric
(single-model + measured savings) and proceed, or hold to the literal 25%
clean-compile gate and stop? Phase 1 needs real provider API keys
(`ANTHROPIC_API_KEY` / `OPENAI_API_KEY`) and a spend cap (`AGENTFOLD_MAX_USD`),
which I will request at that point — not before.

## Methodology / reproducibility

- Official examples fetched from `langchain-ai/langgraph` at pinned commit
  `23961cff61a42b52525f3b20b4094d8d2fba1744`, path
  `docs/docs/tutorials/<name>.ipynb` (the repo's `examples/` copies are now
  redirect stubs).
- Community repos shallow-cloned from `main` and grepped for the same signals;
  repos with no `StateGraph`/LangGraph code on `main` were excluded.
- Signals per workflow: named `add_node` calls, `add_conditional_edges` count,
  `Send(` count (parallel), `interrupt*` presence (human-in-loop), model-id
  strings, and tool imports (`PythonREPL`, `TavilySearch`, `subprocess`,
  `playwright`, DB writes, file writes).
- **Limits:** static analysis can miss dynamically constructed nodes, undercount
  agents built in loops (e.g. hierarchical teams), and misjudge whether a
  model listed in a notebook is actually wired in. Numbers are
  order-of-magnitude honest, not exact; `survey.csv` records the basis per row.
