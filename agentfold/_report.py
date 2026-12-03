"""Shared report helpers: the CLI's verdict labels and its JSON / text renderers.

Moved out of ``cli.py`` unchanged so the CLI and the MCP server
(``agentfold/mcp_server.py``) produce the same labels and wording.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from agentfold.analyze import (
    COMPILABLE,
    NOT_COMPILABLE,
    PARTIAL,
    AnalysisReport,
)
from agentfold.ir import Workflow
from agentfold.llm.pricing import ModelPrice
from agentfold.llm.types import Usage

_VERDICT_LABEL = {
    COMPILABLE: "COMPILABLE",
    PARTIAL: "PARTIAL (compile safe regions, fall back elsewhere)",
    NOT_COMPILABLE: "NOT COMPILABLE",
}


_PROP_LABEL = {
    "same_model": "Prop 1: single shared model",
    "i_tools": "Prop 1(i): deterministic tools",
    "ii_routing": "Prop 1(ii): routing on visible state",
    "iii_decoding": "Prop 1(iii): deterministic decoding",
    "structure": "structural (v0.1 non-goal)",
}


def _usage_from(d: dict[str, Any]) -> Usage:
    return Usage(
        input_tokens=int(d.get("input_tokens", 0)),
        cache_read_tokens=int(d.get("cache_read_tokens", 0)),
        cache_write_tokens=int(d.get("cache_write_tokens", 0)),
        output_tokens=int(d.get("output_tokens", 0)),
    )


def _models_in(wf: Workflow) -> list[str]:
    return sorted({n.model for n in wf.nodes.values() if n.model})


def _render_text(report: AnalysisReport, spec: str, prices: dict[str, ModelPrice]) -> str:
    out: list[str] = [f"agentfold analyze: {spec}", ""]
    out.append(f"Verdict: {_VERDICT_LABEL.get(report.verdict, report.verdict)}")

    wf = report.workflow
    if wf is not None:
        n_cond = len(wf.conditional_edges)
        out.append(
            f"Nodes: {len(wf.nodes)}  Static edges: {len(wf.static_edges)}  "
            f"Conditional: {n_cond}  Entry: {wf.entry}  Finish: {wf.finish}"
        )
        models = _models_in(wf)
        out.append(f"Models: {models or '[unknown]'}")
    out.append("")

    if report.blockers:
        out.append("Blockers (must fall back / cannot compile):")
        for f in report.blockers:
            out.append(f"  [{_PROP_LABEL.get(f.proposition, f.proposition)}] {f.message}")
    if report.risks:
        out.append("Risks (unverified — would need fallback or evidence):")
        for f in report.risks:
            out.append(f"  [{_PROP_LABEL.get(f.proposition, f.proposition)}] {f.message}")
    if not report.findings:
        out.append("No blockers or risks found — all checkable conditions hold.")
    if report.fallback_nodes:
        out.append(f"Nodes to execute separately (fall back): {report.fallback_nodes}")
    out.append("")

    out.append("Cost (configurable price table, USD per 1M tokens):")
    shown = _models_in(wf) if wf is not None else []
    for m in shown:
        p = prices.get(m)
        if p is None:
            out.append(f"  {m}: no price in table")
        else:
            out.append(
                f"  {m}: input ${p.input}  cache-read ${p.cache_read}  "
                f"cache-write ${p.cache_write}  output ${p.output}"
            )
    if report.cost is not None:
        c = report.cost
        out.append(
            f"  Measured: separate ${c.separate_usd:.6f} -> compiled "
            f"${c.compiled_usd:.6f}  (total saved {c.saved_pct:.1f}%, "
            f"input-cost saved {c.input_saved_pct:.1f}%)"
        )
    else:
        out.append(
            "  No measurement supplied; savings are not estimated without data. "
            "Run `agentfold bench` (Phase 5) or pass --measurement FILE."
        )
    return "\n".join(out)


def _report_to_dict(report: AnalysisReport) -> dict[str, Any]:
    wf = report.workflow
    return {
        "verdict": report.verdict,
        "fallback_nodes": report.fallback_nodes,
        "findings": [asdict(f) for f in report.findings],
        "workflow": None
        if wf is None
        else {
            "nodes": sorted(wf.nodes),
            "entry": wf.entry,
            "finish": wf.finish,
            "models": _models_in(wf),
            "conditional_edges": [e.src for e in wf.conditional_edges],
        },
        "cost": None if report.cost is None else report.cost.as_dict(),
    }


def _resolve_model(workflow, requested: str | None, default_model: str) -> str | None:
    if requested:
        return requested
    models = sorted({n.model for n in workflow.nodes.values() if n.model})
    if len(models) == 1:
        return models[0]
    if default_model:
        return default_model
    return None  # ambiguous or unknown


def _render_bench(result, spec: str, model: str) -> str:
    sep, comp = result.separate, result.compiled
    lines = [
        f"agentfold bench: {spec}  (model {model})",
        "",
        f"{'mode':<10} {'quality':>8} {'calls':>6} {'in $':>12} {'total $':>12} {'latency s':>10}",
    ]
    for s in (sep, comp):
        lines.append(
            f"{s.mode:<10} {s.metric_mean:>8.3f} {s.n_calls:>6} "
            f"{s.input_usd:>12.6f} {s.total_usd:>12.6f} {s.latency_s:>10.3f}"
        )
    lines += [
        "",
        f"Input-cost saved: {result.input_cost_saved_pct:.1f}%   "
        f"(total-cost saved: {result.total_cost_saved_pct:.1f}%)",
        f"Quality drop: {result.quality_drop:+.3f}  (allowed {result.max_quality_drop})",
        f"Regression gate: {'PASS' if result.gate_passed else 'FAIL'}",
    ]
    return "\n".join(lines)


def _render_route(rep: dict[str, Any], spec: str) -> str:
    r = rep["route"]
    lines = [
        f"agentfold route: {spec}  (n={rep['n']} queries)",
        "",
        f"{'strategy':<16} {'quality':>8} {'cost $':>10} {'full-rate':>9}",
    ]
    for name in ("always_cheap", "naive_heuristic", "cascade", "always_full", "oracle"):
        s = r[name]
        lines.append(f"{name:<16} {s['quality']:>8.3f} {s['cost_usd']:>10.6f} "
                     f"{s['full_rate']:>9.2f}")
    g = rep["route_gate"]
    lines += [
        "",
        "Two levers stacked:",
        f"  Compile-saving (separate -> compiled, input cost): {rep['compile_saved_pct']:.1f}%",
        f"  Route-saving   (always-FULL -> cascade):           {rep['route_saved_pct']:.1f}%",
        f"  Stacked (illustrative):                            {rep['stacked_saved_pct']:.1f}%",
        "",
        f"Route quality gate (>= {g['frac']:.2f} x FULL quality, cheaper, beats naive): "
        f"{'PASS' if g['passed'] else 'FAIL'}",
    ]
    return "\n".join(lines)
