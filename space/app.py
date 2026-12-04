"""agentfold demo Space: the bundled example graphs, analysed and compiled offline.

Run locally:   python space/app.py        (then open http://127.0.0.1:7860)

What it does, on the ten example graphs that ship with agentfold ONLY:
  * Analyze: nodes, edges, the verdict, Proposition-1 findings, fallback nodes.
  * Compile & run: fold a graph into one conversation with the offline FakeLLM
    and show that single transcript.
  * Measured results: the Phase 1 table, losses included.
  * Live bench (optional): the visitor's own Anthropic key, used for that one
    request only, capped spend.

It never imports, runs or unpickles code or module paths that arrive over the
network: every graph is loaded through agentfold's examples-only loader, which
accepts the bundled example names and nothing else. There is no upload.

The app is also an MCP server (``demo.launch(mcp_server=True)``), exposing the
same examples-only tools. The live bench is hidden from the API and from MCP, so a
key can never arrive as a tool argument.

The logic functions below don't import Gradio, so they are testable without it;
``build_demo`` builds the UI.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Literal

from agentfold.analyze import NOT_COMPILABLE, analyze_graph
from agentfold.compile import compile_from_analysis
from agentfold.llm.client import BudgetedClient
from agentfold.llm.fake import FakeLLM
from agentfold.mcp_server import (
    EXAMPLES,
    PHASE1_RESULTS_MD,
    PHASE1_URI,
    PooledClient,
    ServerSettings,
    SpendPool,
    analyze_impl,
    resolve_graph,
)

EXAMPLE_NAMES = [e[0] for e in EXAMPLES]
# A Literal becomes an enum in the MCP tool schema, so clients see every valid name.
ExampleName = Literal[tuple(EXAMPLE_NAMES)]  # type: ignore[valid-type]
_WHY = {e[0]: e[3] for e in EXAMPLES}
_EXPECTED = {e[0]: e[1] for e in EXAMPLES}
# Compilable examples that ship sample inputs: the ones worth a live bench.
LIVE_EXAMPLES = ["rag_answer", "plan_execute"]
LIVE_MAX_USD = 0.25  # hard ceiling for one live bench, whatever the visitor asks
LIVE_MODEL = "claude-haiku-5-5"
_FAKE_MODEL = "claude-haiku-5-5"

# Examples-only by construction: no project root is ever searched for modules.
SETTINGS = ServerSettings(project_root=Path(tempfile.gettempdir()), examples_only=True)
_NO_LOG = os.devnull  # the demo keeps no run logs

REPO_URL = "https://github.com/Authen09/Agentfold"

QUALITY_NOTE = (
    "**Compilable means folding is allowed, not that quality stays the same.** The "
    "Proposition 1 conditions hold, but in measured runs (see *Measured results*) "
    "some workflows lost quality when compiled. Bench it on your own data, with a "
    "quality metric, before switching."
)


def mcp_url() -> str:
    """This Space's MCP endpoint. Hugging Face sets HF_SPACE_HOST (older name:
    SPACE_HOST), possibly followed by a custom domain after a comma."""
    host = os.environ.get("HF_SPACE_HOST") or os.environ.get("SPACE_HOST") or ""
    host = host.split(",")[0].strip()
    return f"https://{host}/gradio_api/mcp/" if host else \
        "https://<this-space>.hf.space/gradio_api/mcp/"


LIVE_NOTE = (
    "Run separate vs compiled on a real model with **your own** Anthropic key. It "
    "costs a few cents of your credit and stops at your cap (at most ${cap:.2f}). The "
    "key is used for this one request: it is not stored, not logged and never sent to "
    "the API or MCP endpoints. It does travel to this Space's server (over HTTPS), so "
    "use a key with a **low spending limit**, and delete it afterwards if you like."
)


class NotAnExample(ValueError):
    """The requested name is not one of the bundled examples."""


def _spec(name: str) -> str:
    if name not in _WHY:
        raise NotAnExample(
            f"{name!r} is not a bundled example. This Space only runs these: "
            + ", ".join(EXAMPLE_NAMES)
        )
    return f"agentfold._examples.{name}:graph"


def _example_inputs(name: str) -> list[Any]:
    import sys

    resolve_graph(_spec(name), SETTINGS)  # loads the example module (examples-only)
    mod = sys.modules.get(f"_agentfold_example_{name}")
    raw = getattr(mod, "INPUTS", None) or getattr(mod, "TRACE_INPUTS", None) or [{}]
    return list(raw)


# --- logic (no Gradio) -------------------------------------------------------------


def list_examples_data() -> dict[str, Any]:
    return {
        "examples": [
            {"name": n, "expected_verdict": v, "reason": r, "why": why}
            for n, v, r, why in EXAMPLES
        ],
        "note": "This Space runs only these bundled examples. Analyse your own graph "
        "locally with the agentfold CLI, MCP server or Colab notebook.",
    }


def graph_structure(name: str) -> dict[str, Any]:
    """Nodes, static edges and conditional routers, read off the LangGraph builder."""
    graph = resolve_graph(_spec(name), SETTINGS)
    builder = graph.builder
    edges = sorted((str(a), str(b)) for a, b in builder.edges)
    routers = []
    for src, branches in sorted(builder.branches.items()):
        for branch in branches.values():
            ends = getattr(branch, "ends", None)
            routers.append({"from": src, "targets": sorted(map(str, ends.values()))
                            if isinstance(ends, dict) else None})
    return {"nodes": sorted(builder.nodes), "edges": edges, "routers": routers}


def analyze_example_data(name: str) -> dict[str, Any]:
    """The same JSON the local MCP tool returns, plus the graph's structure."""
    out = analyze_impl(SETTINGS, _spec(name))
    out["example"] = name
    out["expected_verdict"] = _EXPECTED[name]
    out["structure"] = graph_structure(name)
    return out


def compile_and_run_data(name: str) -> dict[str, Any]:
    """Compile a bundled example and run it once on the offline FakeLLM."""
    graph = resolve_graph(_spec(name), SETTINGS)
    report = analyze_graph(graph)
    base: dict[str, Any] = {"example": name, "verdict": report.verdict}
    if report.verdict == NOT_COMPILABLE:
        reasons = [f.message for f in report.blockers]
        return {**base, "compiled": False, "transcript": [],
                "explanation": "Not compiled: " + "; ".join(reasons)}
    client = BudgetedClient(FakeLLM(), max_usd=1.0, log_path=_NO_LOG)
    inputs = _example_inputs(name)
    try:
        runner = compile_from_analysis(report, client, default_model=_FAKE_MODEL)
        result = runner.run(inputs[0])
    except Exception as e:  # noqa: BLE001 - report the limitation, don't crash
        return {**base, "compiled": False, "transcript": [], "explanation": (
            f"The compiled run could not reproduce this graph ({type(e).__name__}: {e}). "
            "Its routers read state written by the original node functions, which the "
            "single-conversation simulator replaces with model calls. That is the "
            "Proposition 1(ii) condition the analyzer flags."
        )}
    transcript = [
        {"role": m["role"], "content": str(m["content"])}
        for m in (result.steps[-1].messages if result.steps else [])
    ]
    usage = client.usage_total
    return {
        **base,
        "compiled": True,
        "input": inputs[0],
        "path": [{"node": s.node, "mode": s.mode} for s in result.steps],
        "transcript": transcript,
        "calls": client.n_calls,
        "tokens": {"input": usage.input_tokens, "cache_read": usage.cache_read_tokens,
                   "cache_write": usage.cache_write_tokens, "output": usage.output_tokens},
        "note": "FakeLLM run: the answers are placeholders and caching is simulated. "
        "It shows the shape of the single conversation, not real quality or cost.",
    }


def _anthropic_provider(key: str) -> Any:
    """A provider bound to the visitor's key for THIS request only. The key goes
    into a fresh SDK client object; it is never put in os.environ (other visitors
    share this process), never stored, never logged."""
    import anthropic

    from agentfold.llm.anthropic import AnthropicProvider

    return AnthropicProvider(
        client=anthropic.Anthropic(api_key=key, max_retries=2, timeout=60.0)
    )


def live_bench_text(
    name: str, key: str, max_usd: float, *, provider_factory: Any = None
) -> str:
    """Bench one example with the visitor's own key. Returns Markdown.

    ``provider_factory(key)`` is injectable for tests; by default it builds an
    Anthropic provider bound to ``key``.
    """
    from agentfold.bench.eval import bench
    from agentfold.bench.metrics import constant
    from agentfold.llm.types import BudgetExceeded

    key = (key or "").strip()
    if name not in LIVE_EXAMPLES:
        return f"The live bench runs only on: {', '.join(LIVE_EXAMPLES)}."
    if not key:
        return "Paste an Anthropic API key to run the live bench."
    try:
        cap = min(max(float(max_usd), 0.01), LIVE_MAX_USD)
    except (TypeError, ValueError):
        cap = 0.05
    factory = provider_factory or _anthropic_provider
    pool = SpendPool(cap)

    def make_client() -> Any:
        return PooledClient(factory(key), pool, log_path=_NO_LOG)

    try:
        graph = resolve_graph(_spec(name), SETTINGS)
        workflow = analyze_graph(graph).workflow
        dataset = [{"input": x} for x in _example_inputs(name)]
        res = bench(workflow, dataset, make_client=make_client, model=LIVE_MODEL,
                    metric=constant(), default_model=LIVE_MODEL)
    except BudgetExceeded:
        return (f"Stopped at your cap of ${cap:.2f} after spending ${pool.spent_usd:.5f}. "
                "Raise the cap to finish the run.")
    except Exception as e:  # noqa: BLE001 - never echo the key back
        detail = str(e).replace(key, "***") if key else str(e)
        return f"The live run failed: {type(e).__name__}: {detail[:300]}"
    sep, comp = res.separate, res.compiled
    return "\n".join([
        f"**{name}**, live on `{LIVE_MODEL}` ({len(dataset)} inputs)",
        "",
        "| mode | calls | input $ | total $ |",
        "|---|---|---|---|",
        f"| separate | {sep.n_calls} | {sep.input_usd:.6f} | {sep.total_usd:.6f} |",
        f"| compiled | {comp.n_calls} | {comp.input_usd:.6f} | {comp.total_usd:.6f} |",
        "",
        f"Input-cost saved: **{res.input_cost_saved_pct:.1f}%** "
        f"(total-cost saved {res.total_cost_saved_pct:.1f}%). "
        f"Spent ${pool.spent_usd:.5f} of your ${cap:.2f} cap.",
        "",
        "These examples have no reference answers, so this measures cost only. Short "
        "prompts can fall below the provider's minimum cacheable prefix, so a small or "
        "negative saving here is real behaviour.",
    ])


# --- Markdown renderers for the UI ---------------------------------------------------


def analyze_markdown(name: str) -> tuple[str, str]:
    try:
        d = analyze_example_data(name)
    except NotAnExample as e:
        return str(e), ""
    lines = [f"### {d['verdict_label']}", "", f"*{_WHY[name]}*", ""]
    if d["findings"]:
        for f in d["findings"]:
            lines.append(f"- **{f['label']}** ({f['severity']}): {f['message']}")
    else:
        lines.append("No blockers or risks found: all checkable conditions hold.")
    if d["fallback_nodes"]:
        lines += ["", f"Nodes that run as separate calls: `{', '.join(d['fallback_nodes'])}`"]
    wf = d.get("workflow")
    if wf:
        lines += ["", f"Models: `{', '.join(wf['models']) or 'unknown'}`"]
    if d["verdict"] != "not_compilable":
        lines += ["", QUALITY_NOTE]
    lines += ["", "Cost: not estimated. agentfold never prices a run it hasn't measured."]
    s = d["structure"]
    graph_md = [f"**Nodes:** {', '.join(f'`{n}`' for n in s['nodes'])}", "", "**Edges:**"]
    graph_md += [f"- `{a}` → `{b}`" for a, b in s["edges"]] or ["- (none)"]
    if s["routers"]:
        graph_md += ["", "**Conditional routers:**"]
        for r in s["routers"]:
            targets = ", ".join(f"`{t}`" for t in r["targets"]) if r["targets"] else \
                "targets unknown without tracing"
            graph_md.append(f"- from `{r['from']}` → {targets}")
    return "\n".join(lines), "\n".join(graph_md)


def compile_markdown(name: str) -> tuple[list[dict[str, str]], str]:
    try:
        d = compile_and_run_data(name)
    except NotAnExample as e:
        return [], str(e)
    if not d["compiled"]:
        return [], d["explanation"]
    path = " → ".join(f"{p['node']} ({p['mode']})" for p in d["path"])
    t = d["tokens"]
    summary = (
        f"**Path:** {path}\n\n"
        f"{d['calls']} calls · input tokens {t['input']} · read from cache "
        f"{t['cache_read']} · written to cache {t['cache_write']}\n\n"
        f"_{d['note']}_"
    )
    return d["transcript"], summary


# --- the UI ------------------------------------------------------------------------------

_INTRO = f"""# agentfold

**Will your multi-agent LangGraph workflow fold into one cached conversation?**
agentfold checks the conditions of *Proposition 1* (one shared model,
deterministic tools, routing on visible state, deterministic decoding) and only
compiles where they hold. Its measured results include where compiling *hurts*.

This Space runs **only the ten example graphs bundled with agentfold**, offline.
**Analyse your own graph locally** with the CLI, the MCP server or the Colab
notebook: see the [repository]({REPO_URL}).
"""

def mcp_note() -> str:
    return (
        f"**MCP:** this Space is also an MCP server (examples only). Add `{mcp_url()}` "
        "to any MCP client that supports remote servers. Tools: `list_examples`, "
        "`analyze_example`, `compile_and_run_example`."
    )


def build_demo() -> Any:
    import gradio as gr

    def list_examples() -> dict[str, Any]:
        """List the example graphs bundled with agentfold and their expected verdicts.

        Returns:
            The examples with name, expected verdict, the reason code and a short why.
        """
        return list_examples_data()

    def analyze_example(example: ExampleName) -> dict[str, Any]:
        """Will this bundled example graph compile into one cached conversation?

        Args:
            example: the bundled example graph to analyse (see list_examples).

        Returns:
            The verdict, Proposition-1 findings, fallback nodes, models and the graph's
            nodes and edges. Cost is never estimated without a measurement.
        """
        try:
            return analyze_example_data(example)
        except NotAnExample as e:
            return {"error": str(e)}

    def compile_and_run_example(example: ExampleName) -> dict[str, Any]:
        """Compile a bundled example and run it once on the offline FakeLLM.

        Args:
            example: one of the bundled example names (see list_examples).

        Returns:
            The single cached conversation, the path taken and token counts, or why the
            graph was not compiled. FakeLLM answers are placeholders.
        """
        try:
            return compile_and_run_data(example)
        except NotAnExample as e:
            return {"error": str(e)}

    with gr.Blocks(title="agentfold", analytics_enabled=False) as demo:
        gr.Markdown(_INTRO)
        example = gr.Dropdown(EXAMPLE_NAMES, value="plan_execute", label="Example graph")

        with gr.Tab("Analyze"):
            analyze_btn = gr.Button("Analyze", variant="primary")
            with gr.Row():
                verdict_md = gr.Markdown()
                graph_md = gr.Markdown()
            analyze_btn.click(analyze_markdown, example, [verdict_md, graph_md],
                              api_visibility="private")

        with gr.Tab("Compile & run (FakeLLM)"):
            compile_btn = gr.Button("Compile and run once", variant="primary")
            transcript = gr.Chatbot(label="The single cached conversation", height=480)
            compile_md = gr.Markdown()
            compile_btn.click(compile_markdown, example, [transcript, compile_md],
                              api_visibility="private")

        with gr.Tab("Measured results"):
            gr.Markdown(PHASE1_RESULTS_MD)

        with gr.Tab("Live bench (your key)"):
            gr.Markdown(LIVE_NOTE.format(cap=LIVE_MAX_USD))
            live_example = gr.Dropdown(LIVE_EXAMPLES, value="plan_execute", label="Example")
            live_key = gr.Textbox(label="Anthropic API key", type="password",
                                  placeholder="sk-ant-...")
            live_cap = gr.Slider(0.01, LIVE_MAX_USD, value=0.05, step=0.01,
                                 label="Spend cap (USD)")
            live_btn = gr.Button("Run live bench")
            live_out = gr.Markdown()
            live_btn.click(live_bench_text, [live_example, live_key, live_cap], live_out,
                           api_visibility="private")

        gr.Markdown(mcp_note())

        # The API / MCP surface: structured, examples-only, no key anywhere.
        gr.api(list_examples, api_name="list_examples")
        gr.api(analyze_example, api_name="analyze_example")
        gr.api(compile_and_run_example, api_name="compile_and_run_example")

        @gr.mcp.resource(PHASE1_URI, description="Measured Phase 1 compile results, "
                         "losses included.", mime_type="text/markdown")
        def phase1_results() -> str:
            """The measured Phase 1 compile results (benchmark, losses included)."""
            return PHASE1_RESULTS_MD

        # Gradio discovers MCP resources among registered functions; the resource
        # marker keeps it out of the tool list.
        gr.api(phase1_results, api_name="phase1_results")

    return demo


if __name__ == "__main__":
    build_demo().launch(mcp_server=True)
