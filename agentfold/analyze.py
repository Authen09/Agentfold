"""Compatibility analyzer: can this workflow be compiled, and what would it cost?

Maps a workflow against the paper's Proposition 1 — the conditions under which a
single-agent simulation is *faithful* to the multi-agent original (IDEA.md §1):

  (same model) all agents share one base model;
  (i)   tools are deterministic given their inputs;
  (ii)  routing depends only on visible history + tool outputs;
  (iii) decoding is deterministic (or shares randomness).

Plus the structural non-goals that make a graph unrepresentable or unsafe to
collapse: parallel fan-out / fan-in, nested subgraphs, and human-in-the-loop
interrupts.

Verdict:
  - ``compilable``     — every checkable condition holds and nothing is unknown;
  - ``partial``        — no hard blocker, but something can't be *verified*
                         (unknown model, unproven router targets, non-zero
                         temperature, declared-but-unclassified tools). The honest
                         product (Phase 1 verdict) is to compile the safe regions
                         and fall back elsewhere;
  - ``not_compilable`` — at least one hard blocker (multi-model, fan-out/fan-in,
                         subgraph, human-in-loop, a known-nondeterministic tool).

Everything is evidence-based: we never upgrade a verdict past what we can show.
What the importer cannot see (e.g. tools bound inside node code, or what a router
actually reads) is reported as *unknown* (a risk), never assumed safe.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentfold.importers.langgraph import import_graph, load_graph
from agentfold.ir import UnsupportedGraph, Workflow
from agentfold.llm.pricing import ModelPrice, cost_breakdown
from agentfold.llm.types import Usage

# Verdicts, worst to best.
NOT_COMPILABLE = "not_compilable"
PARTIAL = "partial"
COMPILABLE = "compilable"

# Finding severities.
BLOCK = "block"  # -> not_compilable
RISK = "risk"  # -> partial

# Proposition 1 tags (plus "structure" for the structural non-goals).
P_SAME_MODEL = "same_model"
P_I_TOOLS = "i_tools"
P_II_ROUTING = "ii_routing"
P_III_DECODING = "iii_decoding"
P_STRUCTURE = "structure"


@dataclass
class Finding:
    """One reason the workflow is not (provably) compilable."""

    code: str
    severity: str  # BLOCK | RISK
    proposition: str  # one of the P_* tags
    message: str  # human-readable, names the node(s)


@dataclass
class AnalysisReport:
    verdict: str
    findings: list[Finding] = field(default_factory=list)
    workflow: Workflow | None = None
    cost: CostEstimate | None = None

    @property
    def blockers(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == BLOCK]

    @property
    def risks(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == RISK]


# --- mapping import-time refusals to finding codes --------------------------

# Keyword -> (code, proposition). Matched against the UnsupportedGraph message
# (which agentfold itself writes, so the phrases are stable).
_IMPORT_BLOCKER_MAP: list[tuple[str, str, str]] = [
    ("fan-in", "fan_in", P_STRUCTURE),
    ("fans out", "fan_out", P_STRUCTURE),
    ("parallel entry", "fan_out", P_STRUCTURE),
    ("subgraph", "subgraph", P_STRUCTURE),
    ("conditional entry", "conditional_entry", P_II_ROUTING),
    ("Command(goto", "command_goto", P_II_ROUTING),
    ("multiple routers", "multiple_routers", P_II_ROUTING),
]


def _classify_import_error(exc: UnsupportedGraph) -> Finding:
    msg = str(exc)
    for needle, code, prop in _IMPORT_BLOCKER_MAP:
        if needle in msg:
            return Finding(code=code, severity=BLOCK, proposition=prop, message=msg)
    return Finding(code="unsupported", severity=BLOCK, proposition=P_STRUCTURE, message=msg)


# --- IR-level checks --------------------------------------------------------


def _check_models(wf: Workflow) -> list[Finding]:
    prov = wf.meta.get("model_provenance", {})
    known = {nid: n.model for nid, n in wf.nodes.items() if n.model}
    distinct = sorted(set(known.values()))
    unknown = sorted(nid for nid in wf.nodes if not wf.nodes[nid].model)

    findings: list[Finding] = []
    if len(distinct) >= 2:
        findings.append(
            Finding(
                code="multi_model",
                severity=BLOCK,
                proposition=P_SAME_MODEL,
                message=(
                    f"nodes use {len(distinct)} distinct models {distinct}; "
                    "Proposition 1 requires a single shared base model"
                ),
            )
        )
    if unknown:
        src = "/".join(sorted({prov.get(n, "unknown") for n in unknown}))
        findings.append(
            Finding(
                code="model_unknown",
                severity=RISK,
                proposition=P_SAME_MODEL,
                message=(
                    f"model is unknown for {len(unknown)} node(s) {unknown} "
                    f"(provenance: {src}); cannot verify a single shared model"
                ),
            )
        )
    return findings


def _check_tools(wf: Workflow) -> list[Finding]:
    findings: list[Finding] = []
    for nid, node in wf.nodes.items():
        for tool in node.tools:
            if tool.deterministic is False:
                findings.append(
                    Finding(
                        code="nondeterministic_tool",
                        severity=BLOCK,
                        proposition=P_I_TOOLS,
                        message=(
                            f"node {nid!r} uses tool {tool.name!r} marked "
                            "non-deterministic; Proposition 1 (i) requires "
                            "deterministic tools"
                        ),
                    )
                )
            elif tool.deterministic is None:
                findings.append(
                    Finding(
                        code="tool_determinism_unknown",
                        severity=RISK,
                        proposition=P_I_TOOLS,
                        message=(
                            f"node {nid!r} tool {tool.name!r} has unknown "
                            "determinism; cannot verify Proposition 1 (i)"
                        ),
                    )
                )
    return findings


def _check_routing(wf: Workflow) -> list[Finding]:
    findings: list[Finding] = []
    for edge in wf.conditional_edges:
        prov = wf.router_provenance(edge.src)
        if prov == "unknown":
            findings.append(
                Finding(
                    code="router_targets_unknown",
                    severity=RISK,
                    proposition=P_II_ROUTING,
                    message=(
                        f"router at {edge.src!r} has unknown targets (no static "
                        "path map, not traced); routing cannot be verified"
                    ),
                )
            )
        elif prov == "traced":
            findings.append(
                Finding(
                    code="router_targets_traced",
                    severity=RISK,
                    proposition=P_II_ROUTING,
                    message=(
                        f"router at {edge.src!r} targets were observed by tracing, "
                        "not proven exhaustive; a branch may be unobserved"
                    ),
                )
            )
    return findings


def _check_decoding(wf: Workflow) -> list[Finding]:
    findings: list[Finding] = []
    for nid, node in wf.nodes.items():
        if node.temperature is not None and node.temperature > 0:
            findings.append(
                Finding(
                    code="nonzero_temperature",
                    severity=RISK,
                    proposition=P_III_DECODING,
                    message=(
                        f"node {nid!r} has temperature {node.temperature}; "
                        "non-deterministic decoding risks breaking equivalence "
                        "(Proposition 1 (iii))"
                    ),
                )
            )
    return findings


def _check_human_in_loop(app: Any) -> list[Finding]:
    before = list(getattr(app, "interrupt_before_nodes", []) or [])
    after = list(getattr(app, "interrupt_after_nodes", []) or [])
    nodes = sorted(set(before) | set(after))
    if not nodes:
        return []
    return [
        Finding(
            code="human_in_loop",
            severity=BLOCK,
            proposition=P_STRUCTURE,
            message=(
                f"graph interrupts for human input at {nodes}; "
                "human-in-the-loop is a non-goal in v0.1"
            ),
        )
    ]


def analyze_workflow(wf: Workflow, *, app: Any | None = None) -> list[Finding]:
    """Run all IR-level Proposition-1 checks on an already-imported workflow."""
    findings: list[Finding] = []
    findings += _check_models(wf)
    findings += _check_tools(wf)
    findings += _check_routing(wf)
    findings += _check_decoding(wf)
    if app is not None:
        findings += _check_human_in_loop(app)
    return findings


def verdict_for(findings: list[Finding]) -> str:
    if any(f.severity == BLOCK for f in findings):
        return NOT_COMPILABLE
    if any(f.severity == RISK for f in findings):
        return PARTIAL
    return COMPILABLE


def analyze_graph(graph: Any, *, trace_inputs: list[Any] | None = None) -> AnalysisReport:
    """Analyze a LangGraph graph (object or ``"module:attr"`` spec).

    Import-time refusals (fan-out, fan-in, subgraph, conditional entry, typed
    Command) become a single blocking finding; otherwise the imported IR is
    checked against Proposition 1. The compiled app, if available, is also
    inspected for human-in-the-loop interrupts.
    """
    if isinstance(graph, str):
        graph = load_graph(graph)

    try:
        wf = import_graph(graph, trace_inputs=trace_inputs)
    except UnsupportedGraph as exc:
        finding = _classify_import_error(exc)
        return AnalysisReport(verdict=NOT_COMPILABLE, findings=[finding], workflow=None)

    app = graph if hasattr(graph, "interrupt_before_nodes") else None
    findings = analyze_workflow(wf, app=app)
    return AnalysisReport(verdict=verdict_for(findings), findings=findings, workflow=wf)


# --- cost estimate (configurable price table) -------------------------------


@dataclass
class CostEstimate:
    """Per-run cost of separate vs compiled execution, from MEASURED usage.

    We never fabricate token counts: this takes the two measured ``Usage`` totals
    (naive separate agents, and one compiled cached conversation) and prices them
    with the configurable table. ``saved_pct`` is the input-cost saving — the
    clean caching metric from Phase 1 (output length is a separate confound).
    """

    model: str
    separate_usd: float
    compiled_usd: float
    saved_usd: float
    saved_pct: float
    separate_input_usd: float
    compiled_input_usd: float
    input_saved_pct: float

    def as_dict(self) -> dict[str, float | str]:
        return {
            "model": self.model,
            "separate_usd": round(self.separate_usd, 6),
            "compiled_usd": round(self.compiled_usd, 6),
            "saved_usd": round(self.saved_usd, 6),
            "saved_pct": round(self.saved_pct, 2),
            "input_saved_pct": round(self.input_saved_pct, 2),
        }


def estimate_cost(
    model: str,
    separate_usage: Usage,
    compiled_usage: Usage,
    prices: dict[str, ModelPrice] | None = None,
) -> CostEstimate:
    """Price two MEASURED usage totals and report the saving. Never guesses."""
    sep_in, sep_out = cost_breakdown(model, separate_usage, prices)
    cmp_in, cmp_out = cost_breakdown(model, compiled_usage, prices)
    sep_total, cmp_total = sep_in + sep_out, cmp_in + cmp_out
    saved = sep_total - cmp_total
    saved_pct = (saved / sep_total * 100.0) if sep_total else 0.0
    input_saved_pct = ((sep_in - cmp_in) / sep_in * 100.0) if sep_in else 0.0
    return CostEstimate(
        model=model,
        separate_usd=sep_total,
        compiled_usd=cmp_total,
        saved_usd=saved,
        saved_pct=saved_pct,
        separate_input_usd=sep_in,
        compiled_input_usd=cmp_in,
        input_saved_pct=input_saved_pct,
    )
