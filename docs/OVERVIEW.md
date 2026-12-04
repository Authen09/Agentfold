# agentfold — product map (one page)

What this repo is, which piece to use, and the honest status of each. For the
pitch and quickstarts see the [README](../README.md); for deploying the gateway see
[gateway_deploy.md](gateway_deploy.md); for the long-term engine design see
[ARCHITECTURE.md](ARCHITECTURE.md).

## One principle
**Remove compute you don't need, and prove it's safe before doing it.** Two levers
apply that at two scales. They are independent and stack.

| | **Route** | **Compile** |
|---|---|---|
| **Scale** | within each call | across a multi-agent graph |
| **Idea** | cheap model first, escalate to full only when unsure | fold the graph into one cached conversation |
| **Needs** | nothing about the graph — just the call | the graph, and Proposition 1 to hold |
| **Reach** | **universal** (any OpenAI-compatible harness/model) | graph-specific + narrow (most graphs fail Prop 1) |
| **Shipped as** | a **gateway** (proxy) + `route/` library | a **library + CLI** (`analyze`/`bench`) |
| **Measured** | ~27% cheaper at full quality (benchmark) | ~30% input-cost saving on *foldable* graphs |
| **Maturity** | most-developed, live-proven, hostable (G0–G4) | engine complete; selective by necessity |

**If you only try one thing: the gateway (route).** It's universal, proven, and
needs nothing but a `base_url` change.

## Where each piece lives
- **Gateway** — `agentfold/gateway/` : OpenAI-compatible proxy. `app.py` (endpoint),
  `route_call.py` (cascade + shadow + monitor), `agreement.py` (quality judge),
  `controller.py` (quality floor), `config.py`, `budget_store.py` (SQLite),
  `ratelimit.py`, `dashboard.py`, `__main__.py` (server). Deploy: `Dockerfile`.
- **Route library** — `agentfold/route/` : tiers, verifier, cascade policy (the
  cascade the gateway reuses); `agentfold route` CLI stacks both savings.
- **Compile** — `agentfold/ir.py`, `importers/`, `analyze.py`, `compile.py`,
  `runtime.py`, `bench/` : LangGraph → IR → verdict → fold → measure.
- **Shared LLM layer** — `agentfold/llm/` : `client.py` (budgeted/logged choke
  point), `anthropic.py`, `openai.py`, `multi.py` (cross-provider), `pricing.py`,
  `fake.py` (offline test provider).
- **Budget (null result)** — `agentfold/budget/` : a budget-aware orchestrator
  spike that did **not** beat a one-line baseline. Kept, clearly labeled, as a
  record of what was tried and why it stopped.

- **Ways in (0.3.0)** — the same library, reached four ways:
  - `agentfold` CLI (`analyze` / `bench` / `route`).
  - `agentfold/mcp_server.py` — `agentfold-mcp`, an MCP server for any MCP-compatible
    client. Run it inside your project; your graphs load in a worker subprocess.
    `--transport streamable-http` is examples-only, for demo hosting.
  - `examples/notebooks/agentfold_quickstart.ipynb` — the Colab quickstart (no key needed).
  - `space/` — the Hugging Face Space (Gradio), bundled examples only; also a
    remote MCP endpoint.
  The example graphs ship inside the wheel as `agentfold._examples`.
  **Analyse your own graph locally (CLI, MCP, Colab). The Space demos the bundled
  examples.**

## Status honestly
- **Code:** engine, route, and gateway complete; 390+ tests (offline by default),
  ruff + mypy clean. Gateway live-proven on real Anthropic + OpenAI (routing,
  streaming, multi-turn tools, cross-provider, shadow measurement, the quality-floor
  closed loop).
- **Not done:** multi-replica shared controller state (run single replica / sticky;
  per-key budgets already shared via SQLite), and TLS (terminate at a reverse
  proxy). Both are in the deploy doc.
- **The real gap:** **no production users.** Every number here is measured on
  benchmarks, not on anyone's real traffic. The next move is validation, not code:
  have one team with a real agent bill run a shadow key for a few days and read the
  saving + agreement off the dashboard.

## Which do I use?
- "Cut my bill on whatever I already run" → **gateway (route)**. Shadow first.
- "Fold my specific LangGraph graph into one cached run" → **`agentfold analyze`
  then `bench`** (compile). It will tell you if your graph is even foldable.
- "Show me both on one dataset" → **`agentfold route <graph> --dataset …`**.
