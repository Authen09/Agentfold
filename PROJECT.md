# PROJECT.md — Single-Agent Workflow Compiler (working name: `agentfold`)

> Hand this file to the coding agent at the start of every session. Work ONE phase at a time. Do not start a phase until the previous phase's acceptance tests pass.

## 1. What we are building

An open-source Python library + CLI that takes a LangGraph multi-agent workflow and, when safe, compiles it into a **single-conversation executor**: one LLM conversation that plays each agent's role in turn, so the provider's prompt cache is reused across steps instead of re-sending overlapping context to separate agent calls.

Pitch: cost-cutting middleware for AI agencies. The free hook is `analyze`: "run it on your repo and see what your workflow costs and whether it can be compiled."

### Source idea (be honest about it)
Paper: *Rethinking the Value of Multi-Agent Workflow: A Strong Single Agent Baseline* (ICLR 2026 submission, under review). Key points we rely on:
- Section 3.2 describes a single-LLM simulator: keep one chat history; at each step append the agent's role prompt as a message (treated like a user message), run tools, route using the original edge logic, repeat.
- Proposition 1 says simulation is faithful ONLY IF: (i) tools are deterministic given inputs, (ii) routing depends only on visible history + tool outputs, (iii) decoding is deterministic or shares randomness. And all agents must use the SAME base model.
- Their costs for closed models were SIMULATED ideal KV-cache costs, not measured with real APIs. Savings varied a lot by task (about 0% to 63% in their AFlow comparison), and one task lost quality (HotpotQA F1 72.1 -> 68.4).
- "OneFlow" in the paper is an MCTS search that DESIGNS new workflows. It is NOT a compiler of existing scripts. Our product is the Section 3.2 simulator. The optimizer is an optional later phase.

**Therefore: our first job is to measure real savings with real prompt caching. Never claim savings we have not measured.**

## 2. Non-goals (v0.1)
- No CrewAI support (Phase 8, optional).
- No parallel-branch / fan-out compilation: detect and refuse, or fall back per node.
- No multi-model workflows: detect and refuse.
- No human-in-the-loop nodes.
- No hosted service, no dashboard.

**Distribution (added Dec 2026).** §2's "no hosted service, no dashboard" predates the gateway, which is the one hosted service. agentfold may also ship *demo surfaces*: a local MCP server, a Colab notebook and a Hugging Face Space. Any hosted surface (the Space, or a remote MCP endpoint) works **only on the example graphs bundled with agentfold**. It never imports, runs or unpickles code or module paths that arrive over the network. Analysing your own graph happens in your own environment (CLI, local MCP over stdio, Colab). No new REST service: hosted routing is the gateway.

## 3. Hard rules for the coding agent
1. Python 3.11+, type hints everywhere, `pytest`, `ruff`, `mypy` (non-strict ok). Commit after each passing phase with a clear message.
2. Never put API keys in the repo. Read from env vars. Add `.env` to `.gitignore`.
3. **Cost safety:** every LLM call goes through `agentfold.llm.client`, which (a) logs input/cached/output tokens and USD to `runs/*.jsonl`, and (b) enforces `AGENTFOLD_MAX_USD` (default 5.00). Exceeding it raises `BudgetExceeded`. No direct provider SDK calls elsewhere.
4. Tests must not call real LLMs by default. Use a `FakeLLM`. Real-API tests are marked `@pytest.mark.live` and skipped unless `--live` is passed.
5. Only write inside this project folder. No global installs outside the project virtualenv.
6. Do not claim success without running the tests and showing the output.
7. Do not weaken or delete a test to make it pass. If a test seems wrong, stop and ask.
8. Keep it small: prefer plain dataclasses and functions over frameworks.

## 4. Repo layout
```
agentfold/
  ir.py              # data model (Section 5)
  importers/
    langgraph.py     # LangGraph -> IR
  trace.py           # runtime tracing of real runs
  analyze.py         # compatibility analyzer + cost estimate
  compile.py         # IR -> SingleAgentRunner
  runtime.py         # SingleAgentRunner (the executor)
  llm/
    client.py        # budgeted, logged LLM client
    anthropic.py     # provider adapter with cache_control
    openai.py        # provider adapter (automatic caching)
    fake.py          # FakeLLM for tests
  bench/
    harness.py       # original vs compiled comparison
    judge.py         # scoring helpers
  cli.py             # agentfold analyze|compile|bench
tests/
examples/
  graphs/            # 3+ sample LangGraph workflows
docs/
```

## 5. IR (the contract — do not change without asking)
```python
from dataclasses import dataclass, field
from typing import Callable, Any

@dataclass
class ToolSpec:
    name: str
    fn: Callable[..., Any]
    deterministic: bool | None = None   # None = unknown

@dataclass
class AgentNode:
    id: str
    model: str                # base LLM id
    system_prompt: str
    tools: list[ToolSpec] = field(default_factory=list)
    temperature: float | None = None

@dataclass
class Edge:
    src: str
    dst: str | None           # None when routing is dynamic
    router: Callable[[Any], str] | None = None   # conditional edge
    targets: list[str] = field(default_factory=list)  # possible dst of router

@dataclass
class Workflow:
    nodes: dict[str, AgentNode]
    edges: list[Edge]
    entry: str
    finish: list[str]
    meta: dict = field(default_factory=dict)
```

## 6. Phases and acceptance tests

### Phase 0 — Feasibility survey (no product code)
Collect 20-30 public LangGraph repos/examples. For each, record in `docs/survey.csv`: number of agents, distinct models, has parallel branches, has human-in-loop, tools with side effects, conditional routing yes/no.
**Done when:** `docs/survey.csv` exists and `docs/survey.md` states the % of graphs that satisfy Proposition 1's conditions.
**Decision gate (human):** if under ~25% are compilable, stop and rethink scope.

### Phase 1 — Real savings measurement
Take 3 workflows. Run each (a) as separate agent calls and (b) as one cached conversation, using real provider caching. Log tokens (cached/uncached/output), USD, latency, and quality over 3 trials on 30 examples each.
**Done when:** `docs/phase1_results.md` has a table and a one-paragraph honest conclusion (including cases with no savings or quality loss).

### Phase 2 — IR + LangGraph importer
Implement `ir.py`, `importers/langgraph.py`, `trace.py`.
**Tests:**
- Importing each of 3 example graphs yields the expected node count, edges, and entry/finish.
- Conditional edges: `targets` is filled by static inspection where possible, else by tracing 10+ runs; unknown targets are flagged, not guessed.
- Unsupported constructs raise `UnsupportedGraph` with a clear message (never silently skip).

### Phase 3 — Analyzer
`agentfold analyze <module:graph>` prints: compilable / partial / not compilable, with reasons mapped to Proposition 1 (multi-model, parallel fan-out, non-deterministic or unknown tools, routers reading hidden state, human-in-loop). Also prints a cost estimate from measured token counts using a configurable price table.
**Tests:** a fixture graph for each blocker produces the right verdict and reason.

### Phase 4 — Compiler + runtime
`compile(workflow) -> SingleAgentRunner` with `.invoke(input)` and `.stream(input)` matching the original graph's interface where possible.
Behavior (paper Section 3.2): one growing message list; append each role prompt as a delimited message; execute tools and append results; apply the ORIGINAL routers to the visible transcript; optional compaction operator for long runs; cache-friendly layout (stable prefix, append-only). Uncompilable nodes fall back to separate calls.
**Tests (FakeLLM):**
- Same route taken as the original on scripted inputs.
- Message list is append-only (assert prefix stability across steps).
- Fallback node executes separately and the result is merged correctly.
- Budget limit stops a run with `BudgetExceeded`.

### Phase 5 — Equivalence + eval harness
`agentfold bench` runs original vs compiled on a user-provided golden set (JSONL), reporting task metric, tokens, USD, latency, over N trials. Add a regression gate: fail if quality drops more than a configurable threshold.
**Done when:** the harness reproduces Phase 1 numbers within noise, and a deliberately broken compile triggers the gate.

### Phase 6 — Packaging
CLI polish, README with real measured numbers, 3 worked examples, CI (lint + tests), license (MIT or Apache-2.0), `pyproject.toml`, publish to TestPyPI first.

### Phase 7 — Launch material (human-led)
Write-up with real numbers including losses; landing page; free "analyze" audit offer.

### Phase 8 — Optional extensions (only if Phase 1 shows real savings)
- CrewAI importer (sequential/hierarchical).
- Thin optimizer: designer/critic loop with objective alpha*performance - beta*cost, capped iterations, hard spend limit; ship only if it beats compile-only on at least 2 workflows.

## 7. Working agreement per session
1. Read this file and `git log` first.
2. State which phase and which acceptance test you are working on.
3. Write tests first, then code, then run the tests and show the output.
4. Summarize what changed, what's untested, and any assumption you made. Ask before changing the IR or scope.
