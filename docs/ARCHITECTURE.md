# agentfold — north-star architecture

**Status:** design note. No product code. Proposes IR changes but applies none
(`ir.py` is frozen per AGENTS.md / PROJECT.md §5). Written against the repo at
commit `e3ae4d7`.

> Scope honesty, up front. agentfold today ships one in-scope frontend (the
> LangGraph static importer) and one in-scope fold (sequential cache-fold with
> selective fallback). Everything else named here is **future** — written down so
> the IR boundary does not quietly preclude it, not scheduled. No number in this
> document is stated unless it was measured; measured numbers are cited to the
> file that measured them.

---

## 0. The idea we are designing toward

agentfold's long-term shape is a **compiler**: the fold logic should only ever
touch a neutral IR, never an input format.

```
  frontend (ingest)  →  Agent IR  →  passes (optimize)  →  backend (emit)  →  verify
   per-harness           ir.py        transforms over        executor /        safety gate
   adapters                           the IR, each gated      source              + measurement
```

Write the fold once; add a small adapter per harness. That is how "any workflow
from any harness" is reached without rewriting the engine. The rest of this
document maps that shape onto the repo as it actually is, pressure-tests the IR
against it, and states the invariants that must hold from day one.

---

## 1. The five stages mapped onto THIS repo

| Compiler stage | In this repo | Status vs. the target |
|---|---|---|
| **frontend (ingest)** | `importers/langgraph.py`, `importers/crewai.py`, `trace.py` | Matches in shape (adapters produce IR). Only LangGraph is in scope; CrewAI is the optional Phase 8 adapter; `trace.py` is a LangGraph-specific run tracer, **not** the universal trace path the target wants. |
| **Agent IR** | `ir.py` (`AgentNode`, `Edge`, `Workflow`, `ToolSpec`) | Matches in spirit — a single neutral model all later stages read. Gaps against a non-LangGraph source and future passes are in §2. |
| **passes (optimize)** | `analyze.py` (applicability gate), `compile.py` (the fold + fallback selection), `optimize.py` (search over the fallback set), `route/` (the compute-routing lever) | Partial. One real fold pass exists (sequential cache-fold). The others in §4 are future. `route/` is a proven lever but is **per-call**, not yet an IR pass (see §4). |
| **backend (emit)** | `runtime.py` (`SingleAgentRunner`) | **Named divergence.** A classic backend emits target source; agentfold emits a *runtime executor* that interprets the IR directly. This is a deliberate choice, not an oversight — see §1.1. |
| **verify** | `bench/` (`eval.py`, `metrics.py`, `harness.py`, `route_bench.py`), `analyze.py`, `trace.py` | Matches. Static safety gate (`analyze.py`) + measured equivalence/quality gate (`bench/`) + replay (`trace.py`, `FakeLLM`). Verification is where the "never claim unmeasured savings" rule is enforced. |

### 1.1 Where PROJECT.md already matches this shape, and where it doesn't

**Already matches.**
- The IR boundary is real and respected: `compile.py`, `runtime.py`, and
  `analyze.py` read only `ir.py` shapes, never LangGraph objects. Live LangGraph
  runnables are parked in `Workflow.meta["node_runnables"]`, not in the dataclass
  fields — the importer is the only module that imports LangGraph (lazily).
- Ingest is already pluggable in practice: `analyze.py` lazy-imports the
  LangGraph importer, so a CrewAI-sourced `Workflow` can be analyzed with
  LangGraph absent. Two adapters (`langgraph`, `crewai`) already feed one IR.
- Verify is already evidence-first: `analyze.py` never upgrades a verdict past
  what it can show, and `estimate_cost()` prices only **measured** `Usage`
  totals.

**Doesn't match yet (honest gaps).**
- **"backend (emit)" is a runtime, not an emitter.** `runtime.py` interprets the
  IR; it does not emit a standalone program. Fine for today (the executor *is*
  the product), but the term "backend" in the target diagram should be read as
  "executor backend." A source-emitting backend (e.g. generate a plain `openai`
  script) would be a *second* backend behind the same IR — future.
- **`trace.py` is frontend-specific.** It drives a compiled LangGraph app via
  `.stream(stream_mode="updates")`. The target's universal ingest path is
  trace-based over **OpenTelemetry GenAI spans** (every harness bottoms out at
  LLM + tool calls). That path does not exist yet; §3 keeps the IR from
  precluding it.
- **Passes are not yet independent, individually-gated transforms.** Today the
  fold is one coupled step inside `compile.py` + `runtime.py`. §4 proposes
  factoring the transforms so each is a pass over the IR with its own
  applicability check.
- **One provider only.** PROJECT.md §4 lists `llm/openai.py`; it is **not built**
  (only `llm/anthropic.py` exists and the `pricing.py` table holds three
  Anthropic models). "Any model" is a future-frontend/backend concern the IR must
  not block (§2, `provider` field).

---

## 2. Pressure-testing the IR (§5) against the target

The question: can `AgentNode` / `Edge` / `Workflow` carry what a **non-LangGraph
source** and **future passes** need? Below, each gap and the **minimal additive**
field that closes it. Every proposed field is additive with a safe default, so
existing importers/analyzer/compiler behave identically until something sets it.

> **PROPOSED — needs sign-off, NOT applied.** `ir.py` is unchanged by this
> document.

### 2.1 Edge kind — PROPOSED additive field

**Today:** edge kind is *inferred, not stored*. `Edge.router is None and dst is
not None` ⇒ sequential; `Edge.router is not None` ⇒ branch or loop (a loop is
just a router whose target points back; the cyclic-reflection example relies on
this, bounded by `runtime.max_steps`). Parallel **fan-out** and **fan-in /
map-reduce** are not representable at all — the LangGraph importer *refuses* them
as structural blockers (`structural_issues()` emits `fan_out`; multi-source
fan-in is refused upstream).

**Why it's a gap for the target:** a non-LangGraph source (a declarative spec, an
OTEL trace showing concurrent tool calls) and a future *parallelism-preserving
fold* pass both need to say "these edges are a parallel region" explicitly rather
than have the frontend reject them. Inference off `router`/`dst` cannot express
that.

**PROPOSED:**
```python
# Edge
kind: str | None = None   # None = infer as today; else one of:
                          # "sequential" | "branch" | "loop" | "fan_out" | "map_reduce"
```
Default `None` preserves the current infer-from-shape behavior exactly. A
frontend that *does* understand parallelism can set `kind="fan_out"`, and a
future pass can key off it instead of the importer refusing the graph.

### 2.2 Per-node isolation / trust level — PROPOSED additive field

**Today:** nothing. There is no representation of "this node runs untrusted
output" or "this node is a security boundary." The trust-boundary invariant (§5)
has nowhere to read from.

**PROPOSED:**
```python
# AgentNode
trust: str | None = None   # None = unknown (treat conservatively);
                           # e.g. "trusted" | "sandboxed" | "untrusted"
```
A fold pass must refuse to merge across a trust change (§5). Default `None` means
"unknown," which the pass treats conservatively (do not fold across an unknown
boundary), matching today's all-or-nothing caution.

### 2.3 Provider identity — PROPOSED additive field

**Today:** `AgentNode.model` is a bare model-id string (e.g.
`"claude-haiku-5-5"`). The provider is implicit (Anthropic-only). Proposition 1's
"same base model" is checked on the `model` string; cache ratios live per-model
in `pricing.py`.

**Why it's a gap:** cross-provider routing (a future backend / the gateway design
in `docs/gateway_design.md`) and per-provider cache ratios (§5) need to know
*which provider* serves a model. Overloading the `model` string (e.g.
`"anthropic/claude-haiku-5-5"`) would break every exact-match consumer
(`pricing.PRICES`, `compile.py`'s same-model check).

**PROPOSED:**
```python
# AgentNode
provider: str | None = None   # None = default provider (Anthropic today);
                             # e.g. "anthropic" | "openai"
```
Additive; default `None` keeps every current lookup intact. The same-model fold
check (§5 of `compile.py`) would widen to `(provider, model)` only when the field
is set.

### 2.4 Human-in-the-loop marker — PROPOSED additive field

**Today:** HITL is a **non-goal** (PROJECT.md §2) and is *detected, then
refused*, never represented. `analyze.py._check_human_in_loop` reads
`interrupt_before/after` off the compiled app; `_check_dynamic_interrupt`
heuristically flags in-node `interrupt()`. Both produce `Finding`s; nothing lands
in the IR.

**Why it's a gap for the target:** the "preserved human-in-loop checkpoints"
invariant (§5) requires the IR to *carry* the checkpoint so a fold pass can
preserve it, rather than the frontend rejecting the whole graph.

**PROPOSED:**
```python
# AgentNode
human_checkpoint: bool = False   # True = a HITL interrupt is attached here
```
Default `False` = today's behavior (no node is a checkpoint; HITL graphs are
still refused until a pass learns to preserve the marker). This only *records*
the checkpoint; honoring it is a pass + runtime concern, future.

### 2.5 What the IR already handles well (no change needed)

- **Dynamic routing provenance.** `targets` filled only from evidence
  (`"static"` / `"traced"` / `"unknown"`), tracked in
  `meta["router_provenance"]`; unknowns are refused downstream, never guessed.
  This is exactly the evidence-first posture the target wants — keep it.
- **Tool determinism.** `ToolSpec.deterministic: bool | None` already encodes the
  `None = unknown` three-state that Proposition 1 (i) needs.
- **Escape hatch for source-specific data.** `Workflow.meta` already carries live
  runnables, path maps, and provenance without polluting the contract. New
  *source-specific* needs should land in `meta` first and only graduate to a
  dataclass field when a *second* frontend proves they are cross-source (the four
  proposals above are the cross-source ones).

---

## 3. The three ingestion tiers

All three feed the **same IR**; the fold never learns which tier produced the
workflow.

1. **Static per-framework adapter.** Read the framework's own graph object and
   build the IR directly. **In scope now:** `importers/langgraph.py` (the only
   in-scope frontend). `importers/crewai.py` exists as the optional Phase-8
   adapter (duck-typed, no CrewAI dependency). *Future adapters* (LlamaIndex,
   AutoGen, raw code) are new modules behind the same `-> Workflow` contract.
2. **Trace-based via OpenTelemetry GenAI spans — FUTURE (the universal path).**
   Every harness ultimately emits LLM calls and tool calls; OTEL GenAI semantic
   conventions give a framework-neutral record of them. An OTEL-span frontend
   would reconstruct nodes/edges from spans, making agentfold harness-agnostic
   without an adapter per framework. **Not built.** Note the honest limit:
   today's `trace.py` is *not* this — it traces a live LangGraph app via
   `.stream` to resolve router targets, and is LangGraph-specific. The IR must not
   assume a static graph exists (trace-derived workflows will have
   `router_provenance == "traced"` and incomplete `targets` — already modeled).
3. **Declarative import — FUTURE.** A plain YAML/JSON workflow spec → IR, for
   users who describe a workflow rather than run a framework. None exists. The IR
   is already plain dataclasses, so a declarative loader is a thin deserializer;
   the `kind`/`provider` proposals (§2) are what make a declarative source able to
   state parallelism and provider explicitly.

**In-scope frontend now:** LangGraph static import only. The other two are listed
so the IR boundary (and the §2 proposals) do not preclude them.

---

## 4. The passes — independent, individually-gated transforms over the IR

Target: each optimization is a pass `Workflow -> Workflow` (or
`Workflow -> plan`) with its own one-line applicability check tied to
Proposition 1, independently on/off. Today they are partly coupled inside
`compile.py`/`runtime.py`; factoring them is future work. Proposition 1 (from
PROJECT.md §1, mapped in `analyze.py`): **(same model)**, **(i)** deterministic
tools, **(ii)** routing reads only visible history + tool outputs, **(iii)**
deterministic decoding.

| Pass | What it does | Applicability check (tied to Prop 1) | Scope |
|---|---|---|---|
| **sequential-fold** | Fold a chain of nodes into one growing cached conversation (`runtime.SingleAgentRunner`). | same model across folded nodes (enforced in `compile.py`); (i) tools deterministic/known; (ii) routers read visible history; (iii) temp 0 / deterministic. Nodes failing any check are **fallbacks**, run separately. | **IN SCOPE (current).** This is the shipped fold. |
| **route-elimination** | Drop a conditional edge whose router is provably constant / dead on the measured traces, simplifying the fold. | (ii) router depends only on visible history **and** is shown constant over traced inputs; refuse if `router_provenance == "unknown"`. | Future. |
| **prompt-merge** | Merge adjacent same-role / shared-system prompts to shrink the stable prefix further. | same model + (iii) decoding deterministic, so merged prompt is equivalent; no tool call between the merged turns. | Future. |
| **parallelism-preserving fold** | Fold *within* each branch of a parallel region while keeping the branches concurrent (needs §2.1 `kind="fan_out"`). | each branch independently satisfies the sequential-fold checks; branches share no hidden state (Prop 1 (ii)). | Future. Blocked on the edge-`kind` field; today parallel graphs are refused. |
| **compute-routing (the AGENT\* lever)** | Per unit of work, send the cheap tier first and escalate to the full model only when a verifier is unsure (`route/`). | **independent of Prop 1** — it is a cost/quality tradeoff on a *single* node's call, not a faithfulness transform. Gated instead by a measured quality gate (`route_bench`). | Partly in scope: proven and packaged as a **per-call** cascade (`route/`, measured in `docs/route_results.md`). **Not yet an IR pass** — it does not read `Workflow`; wiring it as a per-node pass over the IR is future. |

Note: `optimize.py` is not itself a transform — it is a **search** over *which*
nodes the sequential-fold keeps vs. sends to fallback (greedy, budget-capped). It
belongs beside the passes as the policy that chooses how aggressively to apply
the sequential-fold, not as a pass in its own right.

**In current scope:** the **sequential-fold** pass (plus `optimize.py`'s search
over it). The **compute-routing** lever is proven but lives outside the IR today.
Everything else in the table is future.

---

## 5. Invariants the IR / interfaces must respect from day one

These are the properties that are expensive to retrofit, so they are stated now
even where enforcement is future.

1. **Observability-first.** OTEL is the throughline — *ingestion* (§3 tier 2),
   *verification*, and eventual *monitoring* all read the same span shape. The IR
   must stay reconstructable from a trace (it already tolerates
   `provenance="traced"` edges with partial `targets`). *Today:* tracing is
   LangGraph-specific (`trace.py`); OTEL is future. Do not add IR fields that
   assume a complete static graph.
2. **Context-window budgeting inside any fold pass.** A fold concatenates context
   the original split across calls, so it can overflow a window the original never
   hit. **Any** fold pass must estimate the folded prefix against the model's
   context window and **refuse or summarise** rather than emit an over-window run.
   *Today:* `runtime.py` supports a `compaction` operator hook and `max_steps`,
   but there is **no window check** — this is a required addition to the fold
   pass, not yet present. (The window size is a model attribute; keep it in the
   configurable price/model table, not a new IR field.)
3. **Trust-boundary refusal.** A fold pass must **never** merge across an
   isolation boundary (§2.2 `trust`). Default-unknown is treated conservatively
   (do not fold across it). Today there is no trust field, so this invariant is
   latent; the §2.2 proposal is what makes it enforceable.
4. **Deterministic replay for verification.** Verification must be reproducible:
   `FakeLLM` is deterministic and simulates prefix caching offline; every call is
   logged to `runs/*.jsonl`. *Honest limit:* the default client log stores token
   **counts, not prompt/response content** (deliberately, so logs can't leak
   secrets), so byte-exact output replay needs a harness that stores answers —
   `route_bench` does this (`docs/route_results.jsonl` holds raw answers and is
   re-gradeable); the general fold path does not yet. Keep verification on stored
   evidence, never on re-generated text.
5. **Per-provider cache ratios.** Cache economics differ by provider and model.
   The price table (`pricing.py`) already holds per-model
   `input/cache_read/cache_write/output` rates, and `FakeLLM` models
   prefix-cache accumulation; the `AnthropicProvider` sets `cache_control`.
   Keeping cache ratios in the **table** (not hard-coded in a pass) is the
   invariant; the §2.3 `provider` field is what lets a second provider's ratios
   coexist.
6. **Preserved human-in-loop checkpoints.** A checkpoint must survive a fold, not
   be optimized away (§2.4 `human_checkpoint`). *Today:* HITL is refused
   wholesale; the invariant is latent until a pass learns to preserve the marker.
7. **Evidence-only verdicts (already upheld — keep it).** No stage may upgrade a
   verdict or claim a saving past measured evidence. `analyze.py` and
   `estimate_cost()` already enforce this; every future pass inherits the rule.

---

## Open questions for Trayush

1. **Edge `kind` (§2.1):** adopt the explicit field now (so a declarative/OTEL
   frontend and the parallelism-preserving fold have somewhere to write), or keep
   refusing parallel graphs at the frontend until a parallel pass is actually
   scheduled?
2. **Provider identity (§2.3):** add `AgentNode.provider`, or encode provider by
   convention in the model string and widen `pricing.PRICES` keys? The field is
   cleaner but touches the frozen contract.
3. **compute-routing as an IR pass (§4):** is lifting `route/` from a per-call
   cascade to a per-node IR pass in scope for agentfold proper, or does that
   belong in the gateway (`docs/gateway_design.md`) where routing already sits
   per-call?
4. **Context-window budgeting (§5.2):** which behavior on overflow is the
   default — hard refuse, or auto-summarise via the existing `compaction` hook?
5. **Backend plurality (§1.1):** do we ever want a *source-emitting* backend
   (emit a plain runnable script) behind the IR, or is the runtime executor the
   only backend we intend to support?
6. **OTEL ingest (§3 tier 2):** is the universal trace-based frontend a real
   near-term direction, or aspirational? It shapes how hard we guard invariant 1.

## What this means for the next in-scope phase

Nothing here changes the current scope: the in-scope frontend is still the
LangGraph static importer, and the in-scope pass is still the sequential
cache-fold with selective fallback. The one concrete, self-contained carry-in
that this architecture surfaces as *missing today* and *within the current fold's
remit* is **invariant §5.2 — a context-window check inside the fold**: the fold
can currently build an over-window prefix that the original multi-agent run never
produced, which is a correctness gap, not a new feature. It uses the existing
`compaction`/`max_steps` hooks and the price/model table, needs no IR change, and
would be the natural next hardening step for the shipped pass. Every other item
above is explicitly future and gated on the sign-offs in the open-questions list.
