# Phase 0 — Feasibility survey

**Question this phase must answer (PROJECT.md):** of real public LangGraph
workflows, what fraction satisfy Proposition 1's conditions and could be
compiled into a single cached conversation? **Decision gate: if under ~25% are
compilable, stop and rethink scope.**

**Date:** 2026-11-11
**Sample:** 28 LangGraph workflows — 21 official `langchain-ai/langgraph`
tutorial examples + 7 community repositories. Raw per-workflow data in
[`survey.csv`](./survey.csv).

> **Honesty note.** Classifications come from inspection of each workflow's
> source (notebook/`.py`) — grep signals (`add_node`, `add_conditional_edges`,
> `Send`, `interrupt*`, model identifiers, tool imports) plus a **source
> verification pass** on the gate-sensitive rows (see below). Community
> awesome-list labels were **discarded** and re-derived from cloned source —
> e.g. `virattt/ai-hedge-fund`, listed as a LangGraph multi-agent project, has
> **no LangGraph code on `main`** and was dropped.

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
  **falls back to a separate call per offending node** (PROJECT.md §6 Phase 4).
- **not** — a *structural* blocker the simulator cannot honor: multiple base
  models, pervasive parallel fan-out, core human-in-the-loop, or side-effecting
  tools that are the point of the workflow.

Note: **conditional routing is not a blocker** — 27/28 workflows use it, and the
router reads the visible history/tool outputs, which Proposition 1 allows.

## Verification pass (gate-sensitive rows re-checked from source)

The clean-compile rate sits right on the 25% gate, so the boundary verdicts were
re-read from actual source rather than left on grep signals. This changed the
result:

- **`extraction-retries`: `not` → `compilable` (corrected).** Grep saw
  `ChatAnthropic`, `ChatOpenAI`, `ChatCohere` and 16 "fallback" hits and I had
  called it cross-provider multi-model fallback. Source shows **only one model
  is constructed** (`ChatAnthropic(claude-3-haiku)`); the other providers appear
  in a prose line *"Or you can use ChatGroq, ChatOpenAI, …"*, and the "fallbacks"
  are **structured-output validation retries on the same model**. It is a
  single-model self-correction loop with no tools → compilable. This single
  correction moved the gate from 23.1% to 25.0%.
- **`usaco`: multi-model confirmed.** Both `claude-3-haiku` and `claude-3-opus`
  are genuinely constructed and wired to different steps. `not` stands (also HITL
  + code execution).
- **`enterprise-deep-research`: `not` confirmed and strengthened.** Default
  models are `o3-mini` **and** `o4-mini` (multi-model), and it parallelizes via
  **`asyncio.gather` (74 sites)** — which a `Send`-only grep misses. Robustly not
  compilable.
- **6 compilable verdicts spot-checked and confirmed** (`self_rag` has zero web
  search + one model; `agent-simulation`, `self-discover`, `tnt-llm`,
  `information-gather`, `reflection` all single-model, no tools/parallel/HITL).
- **Excluded two noisy clones:** `tam159/next-role` (380 `.py` files polluted by
  vendored dependencies — the app graph can't be cleanly isolated) and
  `ac12644/langgraph-starter-kit` (JavaScript/LangGraph.js, no Python to grep).
  Added two clean community rows instead: `seehiong/multi-agent-system` and
  `AKMessi/dealscout` (both single-model, partial).

9 of 28 rows are now marked `source-verified` in the CSV; the rest remain
`static-signals+pattern`/`cloned-source`.

## Results

| Verdict | Count | Share |
|---|---|---|
| **compilable** (clean) | 7 | **25.0%** |
| **partial** (compile + per-node fallback) | 12 | 42.9% |
| **not** (structural blocker) | 9 | 32.1% |
| compilable **or** partial | 19 | **67.9%** |
| single base model (any verdict) | 24 | 85.7% |

**Cleanly compilable (7):** `reflection`, `self-discover`, `self_rag`,
`agent-simulation-evaluation`, `information-gather-prompting`, `tnt-llm`,
`extraction-retries`. These are single-model reasoning/self-correction loops or
deterministic-retrieval RAG with no tools or only a fixed vector store — exactly
the paper's §3.2 pattern.

### Blocker frequency (why the other 21 fail or degrade)

| Blocker | # workflows | Makes it |
|---|---|---|
| Side-effecting tools (code exec, browser, DB/booking writes, media gen) | 12 | partial *or* not |
| Non-deterministic read tools (web search) | ~10 | usually partial |
| Parallel fan-out (`Send`, MCTS, task DAG, `asyncio.gather`) | 6 | not |
| Multiple base models (per-role selection or genuine fallback) | 4 | not |
| Human-in-the-loop (`interrupt`) | 3 | not |

The two **hard** (structural) blockers are **parallel fan-out (6)** and
**multi-model (4)**. Side-effecting and non-deterministic tools are the most
common issue but are mostly *localized* and fall back per node.

### The clearest signal: tutorials vs. production

The cleanly-compilable cases are almost all **official tutorial reasoning
patterns**. Every **large production** system sampled (`open_deep_research`,
`enterprise-deep-research`, `SRAgent`) lands in **not** — each hits *multiple*
structural blockers at once (multi-model **and** parallel **and** sometimes
human-in-loop). Smaller community apps that stay single-model and linear
(`swe-agent`, `seehiong/multi-agent-system`, `dealscout`) land in **partial**.
**The bigger and more production-grade the system, the less compilable it is.**

## Conclusion (honest)

- **Cleanly compilable = 25.0% — exactly on the gate** (up from a pre-
  verification 23.1%; the move came entirely from correctly re-reading
  `extraction-retries`). The literal gate ("under ~25% → stop") is **not**
  triggered, but we are on the knife's edge, so the number should not be
  oversold.
- The more honest picture is the range: **25% compile cleanly, 68% are
  single-model and compilable with per-node fallback, 86% are single-model
  overall.** If one takes the view that a non-deterministic read tool (web
  search) does **not** break a *single live run* — the tool is called once
  either way — then most "partial" cases are effectively compilable and the rate
  is ~68%.
- Compilability is necessary but not sufficient. A workflow can be "compilable"
  and still save ~0% (as the source paper found on some tasks), or be "partial"
  yet save a lot if reasoning turns dominate token cost. **Savings must be
  measured (Phase 1); that, not this percentage, is the real go/no-go.**

### Recommendation for the decision gate (human call)

**Proceed to Phase 1.** The gate is not tripped, and the single-model population
(68–86%) is the honest addressable market.

1. **Headline the metric as "single-model + measured savings,"** not "fully
   compilable." Report the range (25% / 68% / 86%), not a single fragile number.
2. **Pick Phase 1's 3 workflows** to span the cases: `self_rag` (clean,
   deterministic, multi-turn grading) and `reflection` or
   `agent-simulation-evaluation` (clean reasoning loops) to measure best-case
   caching, plus one **partial** single-model multi-agent case
   (`multi-agent-collaboration` or `swe-agent`) to measure the fallback path
   honestly.
3. **Treat the hard blockers as first-class `analyze` verdicts** — multi-model
   and parallel fan-out are common and should produce a clear "not compilable,
   here's the Proposition 1 reason," which is itself the free-audit value.
4. **The real kill signal is Phase 1, not Phase 0:** if measured savings on the
   clean single-model cases are <~10%, stop regardless of this 25%.

**Blocking question for the human before Phase 1:** accept the reframed metric
(single-model + measured savings) and proceed, or hold for a wider survey first?
Phase 1 needs real provider API keys (`ANTHROPIC_API_KEY` / `OPENAI_API_KEY`)
and a spend cap (`AGENTFOLD_MAX_USD`) — requested at that point, not before.

## Methodology / reproducibility

- Official examples fetched from `langchain-ai/langgraph` at pinned commit
  `23961cff61a42b52525f3b20b4094d8d2fba1744`, path
  `docs/docs/tutorials/<name>.ipynb` (the repo's `examples/` copies are now
  redirect stubs).
- Community repos shallow-cloned from `main` and grepped for the same signals;
  repos with no `StateGraph`/LangGraph code on `main`, or with unisolatable
  vendored-dependency noise, were excluded.
- Signals per workflow: named `add_node` calls, `add_conditional_edges` count,
  `Send(` count, `interrupt*` presence, constructed model identifiers, and tool
  imports (`PythonREPL`, `TavilySearch`, `subprocess`, `playwright`, DB/file
  writes).
- **Known limits:** (a) static analysis can miss dynamically constructed nodes
  and undercount agents built in loops (e.g. hierarchical teams); (b) a
  `Send`-only parallelism check **misses `asyncio.gather`/thread-pool
  parallelism** — caught here for `enterprise-deep-research` but may be
  undercounted elsewhere; (c) "distinct models" was the single most error-prone
  column before the verification pass (one flipped verdict). Rows carry their
  `basis` (`source-verified` vs. `static-signals+pattern`/`cloned-source`) in the
  CSV so the confidence of each is explicit.
