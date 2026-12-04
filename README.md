# Agentfold a God Baseline

**Cut your LLM/agent bill two ways — and measure both.** `agentfold` is
cost-cutting middleware for AI agents, built on one principle: *remove compute you
don't need, and prove it's safe before doing it.*

Two independent levers, which stack:

- **Route** — per call, run a **cheap** model and escalate to the **full** model
  only when a verifier is unsure. Delivered as a **gateway** (an OpenAI-compatible
  proxy): point any harness's `base_url` at it and get routing for free, on any
  model, across providers. *Measured ~27% cheaper at full-model quality.*
- **Compile** — fold a multi-node LangGraph workflow into **one cached
  conversation** so the provider's prompt cache is reused across steps. Delivered
  as a **library + CLI** (`analyze` / `bench`). *Measured ~30% input-cost saving on
  foldable graphs — but only safe on some, so it's selective.*

> **Status.** Engine + routing gateway are complete and (mostly) live-proven on
> real providers; 390+ tests, offline by default. **No production users yet** —
> all numbers below are *measured on benchmarks*, not promised on your traffic.
> New here? Read **[`docs/OVERVIEW.md`](docs/OVERVIEW.md)** — the one-page product map.

## Try it

Four ways in. None needs an API key to start.

| Way in | What you get |
|---|---|
| **pip** | `pip install "agentfold[langgraph]"`, then `agentfold analyze mypkg.graph:graph` on your own graph. *Version 0.3.0 (with the MCP server and bundled examples) is not on PyPI yet; until it is, install from a clone: `pip install -e ".[dev]"`.* |
| **MCP** | Use agentfold from Claude Code, Claude Desktop, Cursor, VS Code or any MCP-compatible client. Run it inside your project: see [Use agentfold from any MCP client](#use-agentfold-from-any-mcp-client). |
| **Colab** | [Open the quickstart notebook](https://colab.research.google.com/github/Authen09/Agentfold/blob/main/examples/notebooks/agentfold_quickstart.ipynb): analyse, compile and bench the bundled examples in your browser, plus an optional capped live bench. |
| **Hugging Face Space** | A hosted demo of the bundled examples, which is also a remote MCP endpoint. *Link added once the Space is deployed.* |

Analyse your own graph locally (CLI, MCP, Colab). The Space demos the bundled examples.

---

## The gateway (route, universal) — the fastest way to try it

Any OpenAI-compatible client works unchanged except two lines:

```python
from openai import OpenAI
client = OpenAI(base_url="http://your-gateway:8000/v1", api_key="<a gateway key>")
client.chat.completions.create(model="agentfold-auto", messages=[...])
```

That's the whole integration — no importer, no SDK swap. Works with LangChain,
LlamaIndex, CrewAI, n8n, Langflow, raw code… anything that lets you set a base URL.

**Trust before you flip it on.** Run a key in **shadow mode**: the gateway always
returns the full model (zero quality risk) while measuring, on *your* traffic,
what routing *would* have saved **and** how often the cheap answer agrees with the
full one. When you're convinced, flip to **active** — optionally with a
**quality floor** that auto-tightens routing if live agreement drops.

```bash
# run it (see docs/gateway_deploy.md for Docker, config, TLS, scaling)
AGENTFOLD_MAX_USD=100 python -m agentfold.gateway mygateway.json --host 0.0.0.0

# read the savings + measured quality off the event log
python -m agentfold.gateway.dashboard events.jsonl --by-key
```

Capabilities: streaming, tool / multi-turn tool calls, cross-provider routing
(e.g. Haiku → GPT-4o), per-key budgets + rate limits, hashed keys, a savings
dashboard. Full guide: **[`docs/gateway_deploy.md`](docs/gateway_deploy.md)**.

On a 119-item mixed reasoning set the cascade held **full-model quality at 26.9%
lower cost** and beats a naive length heuristic (`docs/route_results.md`); it is
honest about where it stops (the verifier over-escalates, leaving most of the
oracle's ceiling on the table).

---

## The library (compile, graph-specific)

Many multi-agent workflows are, under the right conditions, equivalent to one LLM
conversation that plays each agent's role in turn — so the provider can cache the
shared prefix. This is the Section 3.2 "single-LLM simulator" from *Rethinking the
Value of Multi-Agent Workflow: A Strong Single Agent Baseline* (ICLR 2026
submission) — not the paper's OneFlow workflow *designer*.

Compilation is faithful only when (**Proposition 1**): tools are deterministic;
routing depends only on visible history + tool outputs; decoding is deterministic;
and every agent uses the **same** base model. `agentfold` detects these and
refuses — or falls back per node — when they don't hold.

```bash
pip install -e ".[dev]"

# Will this graph compile? Reasons mapped to Proposition 1 + a cost estimate.
agentfold analyze examples.graphs.plan_execute:graph

# Measure separate vs compiled on your golden set; non-zero exit if quality drops.
agentfold bench examples.graphs.linear:graph --dataset golden.jsonl \
    --metric exact --max-quality-drop 0.05

# Both levers at once on one QA set.
agentfold route examples.graphs.linear:graph --dataset qa.jsonl \
    --cheap-model claude-haiku-5-5 --full-model claude-sonnet-5-5 --provider anthropic
```

### Measured results (compile, Phase 1)

Ten workflow patterns, run **separate** vs **compiled** on Haiku 5.5, quality
judged on identical captured outputs by an independent Sonnet 5.5 judge over 30
examples each. Method + caveats in
[`docs/phase1_final_verdict.md`](docs/phase1_final_verdict.md).

| Workflow | Input-cost saved | Compiled no-loss (judge) | Verdict |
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
| router_solver | **−3%** | 0% | ❌ hurts (no cost win) |

**Takeaway.** Compiling cut input-token cost in 9 of 10 workflows (~30% avg), but
applying it *unconditionally* degrades quality on most. The right product is
**selective compilation**: compile only where equivalence is expected to hold —
which is what `analyze` decides and `bench` verifies.

Worked examples: `python -m examples.run_examples` (see `examples/README.md`).

---

## Use agentfold from any MCP client

`agentfold-mcp` is an MCP server, so agentfold works with any MCP-compatible
client: Claude Code, Claude Desktop, Cursor, VS Code, Windsurf / Devin Desktop and
others. It exposes these tools:

| Tool | What it does |
|---|---|
| `analyze_workflow` | verdict + Proposition-1 findings + fallback nodes (cost only from a measurement) |
| `bench_workflow` | separate vs compiled, quality next to cost, regression gate |
| `route_report` | compile-saving and route-saving on one QA set |
| `gateway_savings` | read-only summary of a gateway event log |
| `list_examples` | the bundled example graphs and their expected verdicts |

plus the resource `agentfold://results/phase1` (the measured table above, losses
included), so agents quote measured numbers instead of inventing them.

> `agentfold-mcp` ships in **agentfold 0.3.0**. Until that is on PyPI, install
> from a clone: `pip install -e ".[mcp,langgraph]"`.

**The one thing to get right: run the server inside your project's environment.**
To analyse *your* graphs, the server has to import your code, so it must run in
the environment where your code and LangGraph are installed:

```bash
cd /abs/path/to/your-project
.venv/bin/pip install "agentfold[mcp]"     # into the project's own venv
.venv/bin/agentfold-mcp                     # or: uv run agentfold-mcp
```

An isolated `uvx --from "agentfold[mcp,langgraph]" agentfold-mcp` can't import
your project's dependencies, so in practice it only reaches the bundled examples.
On Windows the script is `.venv\Scripts\agentfold-mcp.exe`.

In every config below, replace `/abs/path/to/your-project` and use **absolute
paths**: desktop apps don't start in your project folder.

**Or let the server write the config for you.** From your project folder, run the
server from the project's environment with `--print-config` and the client name
(`claude-code`, `claude-desktop`, `cursor`, `vscode`, `devin` or `generic`):

```bash
.venv/bin/agentfold-mcp --print-config claude-desktop
```

It prints a ready-to-paste config with this environment's absolute paths filled
in, says where the config goes, and warns if `mcp` or LangGraph is missing from the
environment. Safety flags you add (`--allow`, `--allow-trace`, `--timeout`,
`--runs-dir`) are carried into the config.

### Claude Code

```bash
cd /abs/path/to/your-project
claude mcp add --transport stdio agentfold -- \
  /abs/path/to/your-project/.venv/bin/agentfold-mcp --project-root /abs/path/to/your-project
claude mcp get agentfold        # should show "✔ Connected"
```

Everything after `--` is passed to the server untouched. The default scope is
`local` (just you, this project); `--scope project` writes a shared `.mcp.json`
instead. Remove it with `claude mcp remove agentfold`.
([docs](https://code.claude.com/docs/en/mcp))

### Claude Desktop

Edit `claude_desktop_config.json` (Claude menu → Settings… → Developer → Edit
Config). It lives at `~/Library/Application Support/Claude/claude_desktop_config.json`
on macOS and `%APPDATA%\Claude\claude_desktop_config.json` on Windows:

```json
{
  "mcpServers": {
    "agentfold": {
      "command": "/abs/path/to/your-project/.venv/bin/agentfold-mcp",
      "args": ["--project-root", "/abs/path/to/your-project"]
    }
  }
}
```

Then quit Claude Desktop completely and start it again.
([docs](https://modelcontextprotocol.io/docs/develop/connect-local-servers))

### Cursor

Create `.cursor/mcp.json` in your project (or `~/.cursor/mcp.json` for every
project). `${workspaceFolder}` is the folder that contains `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "agentfold": {
      "command": "${workspaceFolder}/.venv/bin/agentfold-mcp",
      "args": ["--project-root", "${workspaceFolder}"]
    }
  }
}
```

(Format as documented at
[docs.grok.com/build/agents-window/mcp](https://docs.grok.com/build/agents-window/mcp),
where Cursor's MCP docs link leads as of 3 Dec 2026.)

### VS Code (GitHub Copilot)

Create `.mcp.json` at the workspace root:

```json
{
  "mcpServers": {
    "agentfold": {
      "type": "stdio",
      "command": "/abs/path/to/your-project/.venv/bin/agentfold-mcp",
      "args": ["--project-root", "/abs/path/to/your-project"]
    }
  }
}
```

Run **MCP: List Servers** to check it. This workspace-root form takes no `cwd`,
hence the absolute paths. The older `.vscode/mcp.json` format (top-level key
`"servers"`) still works, but VS Code marks it deprecated.
([docs](https://code.visualstudio.com/docs/copilot/customization/mcp-servers))

### Windsurf / Devin Desktop

Windsurf's MCP docs now lead to Devin Desktop. Add the server to
`.devin/mcp_config.json` in your project, or to `~/.config/devin/mcp_config.json`
(`%APPDATA%\devin\mcp_config.json` on Windows) for every project:

```json
{
  "mcpServers": {
    "agentfold": {
      "command": "/abs/path/to/your-project/.venv/bin/agentfold-mcp",
      "args": ["--project-root", "/abs/path/to/your-project"]
    }
  }
}
```

([docs](https://docs.devin.ai/cli/extensibility/mcp/configuration.md))

### Any other stdio client

Give it this command and arguments; most clients use the same `mcpServers` shape:

```json
{
  "command": "/abs/path/to/your-project/.venv/bin/agentfold-mcp",
  "args": ["--project-root", "/abs/path/to/your-project"],
  "env": { "AGENTFOLD_MAX_USD": "1.00" }
}
```

**Keys and spend.** The default provider is the offline `fake`, which costs
nothing. A real run needs `provider="anthropic"` plus a `max_usd` (the total for
that run, shared by all its model calls and also capped by `AGENTFOLD_MAX_USD`),
and `ANTHROPIC_API_KEY` in the server's environment. No tool accepts a key as an
argument.

Many MCP clients start the server with only a few environment variables (`PATH`,
`HOME` and similar), so a key exported in your shell may not reach it. Give the key
to the server through the client's own `env` setting, for example
`claude mcp add --env ANTHROPIC_API_KEY=... --transport stdio agentfold -- ...`
or an `"env"` block like the one above. Don't put keys in a config file you
commit, such as a shared `.mcp.json`.

### What the server will and won't do

Tool arguments can come from a model that read something malicious, so the
server treats them as untrusted:

- It only loads a `module:attr` that lives under `--project-root` (narrow it
  further with `--allow myapp.graphs`) or is a bundled example, and it never
  calls the attribute: it has to already be a graph object.
- Your graphs load in a short-lived worker process with a `--timeout` (default
  900 s). A crash, `sys.exit` or hang in your code fails that one call, not the
  server, and each call sees your latest code.
- `trace_inputs` runs your graph's own node functions, so it is off unless you
  start the server with `--allow-trace`.
- File arguments must sit under the project root. Run logs go to
  `<project>/runs/` (change with `--runs-dir`).

### Hosted demo: streamable HTTP (bundled examples only)

```bash
agentfold-mcp --transport streamable-http --host 0.0.0.0 --port 8000
# endpoint: http://<host>:8000/mcp
claude mcp add --transport http agentfold-demo http://127.0.0.1:8000/mcp
```

This mode is **examples-only, enforced in code**: it loads only the bundled example
graphs, uses only the offline `fake` provider, refuses file arguments, and doesn't
offer `route_report` or `gateway_savings`. It is for demo hosting, not your
graphs. The MCP SDK turns on DNS-rebinding protection only for localhost binds;
when you expose it, put it behind a reverse proxy with TLS. Claude Desktop and
claude.ai add remote servers as custom connectors (Customize → Connectors),
which need a public HTTPS URL on port 443.

**Analyse your own graph locally (CLI, MCP, Colab). The Space demos the bundled
examples.**

---

## How it fits together

```
                    ┌─ gateway/  (OpenAI-compatible proxy) ──▶ ROUTE: cheap→verify→escalate
harness / caller ──▶┤                                         + shadow measurement + quality floor
                    └─ importers → ir.py → analyze → compile → runtime ──▶ COMPILE: fold to one
                                                     + bench                cached conversation
                              every LLM call ──▶ llm/client (budgeted + logged)
```

- **Route** (`agentfold/route/`, `agentfold/gateway/`): the cascade + the proxy.
- **Compile** (`agentfold/{ir,analyze,compile,runtime}.py`, `importers/`): the
  library; refuses what it can't represent rather than guessing.
- **Shared** (`agentfold/llm/`): one budgeted, logged client; providers for
  Anthropic and OpenAI; a configurable price table.
- **`agentfold/budget/`**: a *documented null result* — a budget-aware orchestrator
  spike that honestly did **not** beat a one-line baseline (`docs/budget_phase1.md`).
  Kept for integrity, not shipped.

## Cost safety

Every LLM call goes through `agentfold.llm.client`, which logs
input/cached/output tokens and USD and enforces `AGENTFOLD_MAX_USD` (default 5.00).
API keys are read from environment variables only — never committed.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check . && mypy agentfold && pytest     # unit tests use a FakeLLM (offline)
pytest --live                                # also runs real-provider tests (costs money)
```

## License

[Apache-2.0](LICENSE).
