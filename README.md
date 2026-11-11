# agentfold

Compile a [LangGraph](https://github.com/langchain-ai/langgraph) multi-agent
workflow into a **single cached conversation** — when it is provably safe to do
so — so a provider's prompt cache is reused across steps instead of re-sending
overlapping context to separate agent calls.

> **Status: pre-alpha, Phase 0.** No measured savings claims yet. The whole point
> of the early phases is to *measure* real savings with real prompt caching
> before promising anything. See `PROJECT.md` for the full plan.

## Idea in one line

Many multi-agent workflows are, under the right conditions, equivalent to one LLM
conversation that plays each agent's role in turn. Collapsing them lets the
provider cache the shared prefix. This is the Section 3.2 "single-LLM simulator"
from *Rethinking the Value of Multi-Agent Workflow: A Strong Single Agent
Baseline* (ICLR 2026 submission) — not the paper's OneFlow workflow *designer*.

Compilation is only faithful when (Proposition 1):

1. tools are deterministic given their inputs,
2. routing depends only on visible history + tool outputs,
3. decoding is deterministic or shares randomness, and
4. every agent uses the **same** base model.

`agentfold` detects these conditions and refuses (or falls back per node) when
they do not hold.

## Planned CLI

```
agentfold analyze <module:graph>   # compilable / partial / not — with reasons + cost estimate
agentfold compile <module:graph>   # IR -> SingleAgentRunner
agentfold bench   <module:graph>   # original vs compiled: metric, tokens, USD, latency
```

## Cost safety

Every LLM call goes through `agentfold.llm.client`, which logs
input/cached/output tokens and USD to `runs/*.jsonl` and enforces
`AGENTFOLD_MAX_USD` (default 5.00). API keys are read from environment variables
only — never committed.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check . && mypy agentfold && pytest        # unit tests use a FakeLLM
pytest --live                                   # also runs real-provider tests (costs money)
```

## License

Apache-2.0 (see `PROJECT.md` Phase 6).
