---
title: agentfold
emoji: 🪢
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Can a LangGraph workflow fold into one cached chat?
tags:
  - mcp-server
  - langgraph
  - agents
  - llm
  - cost
---

# agentfold demo

[agentfold](https://github.com/Authen09/Agentfold) checks whether a multi-agent
LangGraph workflow can be compiled into **one cached conversation**, and only
compiles it where the conditions of *Proposition 1* hold (one shared model,
deterministic tools, routing on visible state, deterministic decoding).

This Space runs **only the ten example graphs bundled with agentfold**, offline:

- **Analyze:** nodes, edges, the verdict, Proposition-1 findings and fallback nodes.
- **Compile & run:** fold a graph into one conversation with the offline FakeLLM
  and show that single transcript.
- **Measured results:** the Phase 1 table, losses included.
- **Live bench (optional):** separate vs compiled on a real model with *your own*
  Anthropic key, capped at $0.25. The key is used for that one request only: it is
  not stored, not logged and never exposed to the API or MCP endpoints.

**Analyse your own graph locally** (CLI, MCP server or Colab notebook). The Space
never imports, runs or unpickles code or module paths sent to it, and has no upload.

## MCP

This Space is also an MCP server, examples only:

```
https://<this-space>.hf.space/gradio_api/mcp/
```

Tools: `list_examples`, `analyze_example`, `compile_and_run_example`.
Resource: `agentfold://results/phase1` (the measured table).

On free hardware a Space goes to sleep after 48 hours without visitors, so the
first call after a quiet spell waits while it wakes up. Raise your client's
timeout, or open the Space page once, if that call times out.

For the live bench, use a key with a low spending limit: the key travels to the
Space's server over HTTPS for that one request.

## Run it locally

```bash
pip install -r requirements.txt
python app.py        # http://127.0.0.1:7860
```
