# agentfold gateway — universal routing proxy (design)

**Goal:** deliver the **route** lever to *any* harness (LangChain, CrewAI, n8n/Zapier AI nodes,
raw code) and *any* model, with zero per-harness code — by sitting between the harness and the
model providers as an **OpenAI-compatible endpoint**. The harness points its `base_url` at the
gateway and thinks it's talking to OpenAI; the gateway runs the cheap-first-then-escalate cascade
underneath.

> Scope note (honest): the gateway delivers **route**, not full **compile**. Compiling a
> multi-node workflow into one cached run needs to understand the graph (that stays with the
> importers). The gateway *can* pass provider prompt-caching through, which recovers some
> repeated-context cost, but the big compile fold is out of scope here.

## 1. How a user adopts it (the whole point)

Any OpenAI-compatible client, unchanged except two lines:

```python
# LangChain, CrewAI, LlamaIndex, raw openai SDK, n8n/Zapier "OpenAI" node — all the same
client = OpenAI(base_url="https://gw.yourdomain/v1", api_key="sk-agentfold-TEAMKEY")
client.chat.completions.create(model="agentfold-auto", messages=[...])
```

`model="agentfold-auto"` is an **alias** the gateway maps to a (cheap, full) pair it manages.
That's the entire integration. No importer, no SDK swap.

## 2. Request flow

```
harness --(OpenAI /v1/chat/completions)--> gateway
  1. authenticate API key; look up its budget + route config
  2. parse request: messages, model alias, stream?, tools?
  3. guard rails (passthrough to FULL, no routing) when:
        - request has tools/function-calling (no final answer to verify), OR
        - routing disabled for this key, OR
        - budget for this key is exhausted (fail-open to full, or 402 — configurable)
  4. CASCADE:
        cheap_resp = CHEAP.complete(messages)            # metered
        verdict    = verifier(messages, cheap_resp)       # heuristic, or 1 cheap YES/NO call
        answer     = cheap_resp if verdict.confident else FULL.complete(messages)  # escalate
  5. log {key, tier_used, escalated, cost_usd, latency}
  6. return an OpenAI-format response (or stream it), with headers:
        x-agentfold-tier: cheap|full     x-agentfold-cost-usd: 0.0003     x-agentfold-escalated: true
```

Per-call routing (each harness node is its own call) rather than per-task — still the same win,
just at call granularity.

## 3. Shadow mode (the trust feature — build it first)

A key can run in **observe** mode: the gateway **always returns FULL** (so quality is never at
risk), but it *also* runs the cheap tier + verifier in the background and logs what the cascade
*would* have done — the would-be tier, would-be cost, and whether cheap agreed with full. After a
few days the client sees "routing would have saved X% on your real traffic at Y% agreement" with
**zero risk**, then flips to **active** mode. This is how you earn trust before touching their
quality.

## 4. Components (reuse vs. new)

**Reuse (already in agentfold):**
- `llm/pricing.py`, `llm/client.py` (`BudgetedClient` — metering + JSONL logging),
- `route/tiers.py` (`make_llm_tier`), `route/verifier.py` (binary / heuristic / scored),
- `route/policy.py` cascade logic (adapted to a single call),
- `llm/anthropic.py` provider; `route_bench` accounting for the shadow-mode report.

**New (`agentfold/gateway/`):**
- `app.py` — ASGI server (FastAPI) exposing `POST /v1/chat/completions` (OpenAI) and, later,
  `POST /v1/messages` (Anthropic-native). `GET /healthz`, `GET /v1/models`.
- `translate.py` — pure functions: OpenAI request ⇄ internal `messages`/`system`; `LLMResponse`
  ⇄ OpenAI response + `usage`. (Mirrors the existing `smol_model.to_provider_messages`.)
- `route_call.py` — the per-call cascade: cheap → verify → escalate, with the tool/stream/budget
  guards. Pure core, provider injected, FakeLLM-tested.
- `config.py` — load routes, per-key budgets, verifier mode (below).
- `budget_store.py` — per-key spend tracking (in-memory for dev; Redis/SQLite pluggable) so caps
  survive restarts and span processes.
- `providers/openai.py` — an `OpenAIProvider` implementing the `Provider` protocol, so a tier can
  be a GPT model (cross-provider routing). Anthropic already exists.

## 5. Config (example)

```yaml
providers:
  anthropic: { api_key_env: ANTHROPIC_API_KEY }
  openai:    { api_key_env: OPENAI_API_KEY }
routes:
  agentfold-auto:                      # the alias clients send as `model`
    cheap: anthropic/claude-haiku-5-5
    full:  anthropic/claude-sonnet-5-5
    verifier: binary                   # binary | heuristic | scored | off
  gpt-auto:
    cheap: openai/gpt-cheap
    full:  openai/gpt-full
keys:
  sk-agentfold-TEAMKEY:
    mode: shadow                       # shadow | active
    route: agentfold-auto
    monthly_cap_usd: 500
    on_cap: fail_open                  # fail_open (use full) | reject (402)
```

## 6. The hard parts, handled honestly

- **Latency.** The cascade adds a verifier call and a possible escalation. Mitigations: default
  `verifier: heuristic` (no extra call) for latency-sensitive keys; `binary` (one small cheap
  call) when quality matters more; run the verifier concurrently where possible. Document the
  added latency per mode.
- **Streaming.** Routing needs the full cheap answer before deciding, so for `stream:true` the
  gateway buffers the cheap response, verifies, then streams the chosen answer (first-token
  latency rises). A per-key `stream_passthrough: full` option skips routing for streamed calls.
- **Tool / function calls.** A tool-call turn has no final answer to verify → passthrough to full
  (configurable: always-full for tool turns). Route only content-producing turns.
- **Per-call ≠ per-task budget.** Replace the per-query cap with a **per-key** monthly cap +
  per-request ceiling, tracked in `budget_store`. `BudgetedClient` still meters each call.
- **Correctness first.** Any verifier/escalation error fails **open** to the full model and logs
  it — the gateway never drops or corrupts a request. Responses are schema-valid OpenAI output.
- **Quality proof.** Never claim a saving you didn't measure on their traffic — shadow mode is the
  measurement; the quality gate from `route_bench` is reused to report it.

## 7. Build plan (phased, same discipline as the rest of the repo)

- **G0 — core proxy (FakeLLM-tested).** `/v1/chat/completions`, non-stream, no tools,
  single-provider (Anthropic), cascade + **shadow mode**, metering + per-key budget.
  *Acceptance:* a `openai`-SDK / LangChain `ChatOpenAI(base_url=…)` call returns a valid response;
  the log shows the tier decision; shadow mode returns full while logging the would-be saving.
- **G1 — streaming + tool passthrough + fail-open paths.** *Acceptance:* streamed + tool requests
  return correct results; a forced verifier error falls back to full and is logged.
- **G2 — `OpenAIProvider`.** Cross-provider routing (e.g. Haiku cheap ↔ GPT full).
  *Acceptance:* a route with mixed providers works end to end.
- **G3 — prompt-cache passthrough + a savings dashboard** (reads the gateway's JSONL logs).
- **G4 — deploy:** Dockerfile, auth, rate limits, a one-command run.

Each phase: tests first, `pytest`+`ruff`+`mypy` green, FakeLLM by default, live gated by `--live`.

## 8. What this does NOT do (so expectations are honest)

- It does not *compile* a graph (no repeated-context fold beyond provider caching) — that needs an
  importer.
- It routes per call, not per whole task.
- Savings depend on the model pair and the traffic; they are measured in shadow mode, never assumed.
