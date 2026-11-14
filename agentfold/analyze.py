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

from agentfold.ir import AgentNode, Workflow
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
    nodes: list[str] = field(default_factory=list)  # node ids this implicates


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

    @property
    def fallback_nodes(self) -> list[str]:
        """Nodes implicated in a blocker/risk — what selective compilation would
        execute separately rather than fold into the shared conversation."""
        return sorted({n for f in self.findings for n in f.nodes})


# --- IR-level checks (operate on primitives so they work pre-import too) -----


def _check_models(
    nodes: dict[str, AgentNode], provenance: dict[str, str]
) -> list[Finding]:
    known = {nid: n.model for nid, n in nodes.items() if n.model}
    distinct = sorted(set(known.values()))
    unknown = sorted(nid for nid, n in nodes.items() if not n.model)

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
                nodes=sorted(known),
            )
        )
    if unknown:
        src = "/".join(sorted({provenance.get(n, "unknown") for n in unknown}))
        findings.append(
            Finding(
                code="model_unknown",
                severity=RISK,
                proposition=P_SAME_MODEL,
                message=(
                    f"model is unknown for {len(unknown)} node(s) {unknown} "
                    f"(provenance: {src}); cannot verify a single shared model"
                ),
                nodes=unknown,
            )
        )
    return findings


def _check_tools(nodes: dict[str, AgentNode]) -> list[Finding]:
    findings: list[Finding] = []
    for nid, node in nodes.items():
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
                        nodes=[nid],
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
                        nodes=[nid],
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
                    nodes=[edge.src],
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
                    nodes=[edge.src],
                )
            )
    return findings


def _check_decoding(nodes: dict[str, AgentNode]) -> list[Finding]:
    findings: list[Finding] = []
    for nid, node in nodes.items():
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
                    nodes=[nid],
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
            nodes=nodes,
        )
    ]


def _check_dynamic_interrupt(runnables: dict[str, Any]) -> list[Finding]:
    """Best-effort: a node whose code references ``interrupt`` likely calls the
    dynamic HITL ``interrupt()``. Static ``interrupt_before/after`` is caught by
    :func:`_check_human_in_loop`; this covers the in-node form, which LangGraph
    records nowhere. Reported as a RISK (not a block) because the name reference
    is a heuristic, not proof.
    """
    findings: list[Finding] = []
    for nid, runnable in runnables.items():
        fn = getattr(runnable, "func", None) or runnable
        code = getattr(fn, "__code__", None)
        # a global ref shows in co_names; a closed-over ref in co_freevars.
        names = set(getattr(code, "co_names", ()) or ()) | set(
            getattr(code, "co_freevars", ()) or ()
        )
        if "interrupt" in names:
            findings.append(
                Finding(
                    code="dynamic_interrupt",
                    severity=RISK,
                    proposition=P_STRUCTURE,
                    message=(
                        f"node {nid!r} appears to call interrupt() (dynamic "
                        "human-in-the-loop); cannot confirm statically"
                    ),
                    nodes=[nid],
                )
            )
    return findings


def analyze_workflow(wf: Workflow, *, app: Any | None = None) -> list[Finding]:
    """Run all IR-level Proposition-1 checks on an already-imported workflow."""
    prov = wf.meta.get("model_provenance", {})
    findings: list[Finding] = []
    findings += _check_models(wf.nodes, prov)
    findings += _check_tools(wf.nodes)
    findings += _check_routing(wf)
    findings += _check_decoding(wf.nodes)
    findings += _check_dynamic_interrupt(wf.meta.get("node_runnables", {}))
    if app is not None:
        findings += _check_human_in_loop(app)
    return findings


def verdict_for(findings: list[Finding]) -> str:
    if any(f.severity == BLOCK for f in findings):
        return NOT_COMPILABLE
    if any(f.severity == RISK for f in findings):
        return PARTIAL
    return COMPILABLE


def _per_node_from_builder(
    builder: Any,
) -> tuple[dict[str, AgentNode], dict[str, str], dict[str, Any]]:
    """Build per-node AgentNodes + provenance + runnables directly from the
    builder, so model/tool/decoding checks work even when the graph is
    structurally un-importable."""
    from agentfold.importers.langgraph import _node_from_spec  # lazy: optional dep

    nodes: dict[str, AgentNode] = {}
    provenance: dict[str, str] = {}
    runnables: dict[str, Any] = {}
    for nid, spec in builder.nodes.items():
        node, runnable, model_prov = _node_from_spec(nid, spec)
        nodes[nid] = node
        provenance[nid] = model_prov
        runnables[nid] = runnable
    return nodes, provenance, runnables


def analyze_graph(graph: Any, *, trace_inputs: list[Any] | None = None) -> AnalysisReport:
    """Analyze a LangGraph graph (object or ``"module:attr"`` spec).

    Reports *every* reason a graph is not compilable, not just the first: all
    structural blockers (fan-out, fan-in, subgraph, conditional entry, Command,
    multiple routers), plus the node-level Proposition-1 checks — which run off
    the builder, so multi-model / tool / decoding / HITL problems are surfaced
    even when the graph is structurally un-importable. Routing checks (which need
    the IR and optional tracing) are added when the graph does import.
    """
    # Lazy import: analyze_graph needs the LangGraph importer, but the IR-level
    # checks (analyze_workflow and below) do not — so a CrewAI-sourced workflow
    # can be analyzed without LangGraph installed.
    from agentfold.importers.langgraph import (
        builder_of,
        import_graph,
        load_graph,
        structural_issues,
    )

    if isinstance(graph, str):
        graph = load_graph(graph)

    builder = builder_of(graph)
    findings: list[Finding] = []

    structural = structural_issues(builder)
    findings += [
        Finding(code=code, severity=BLOCK, proposition=prop, message=msg)
        for code, prop, msg in structural
    ]

    nodes, provenance, runnables = _per_node_from_builder(builder)
    findings += _check_models(nodes, provenance)
    findings += _check_tools(nodes)
    findings += _check_decoding(nodes)
    findings += _check_dynamic_interrupt(runnables)
    findings += _check_human_in_loop(graph)

    # Routing checks need the IR (and optional tracing); only importable graphs
    # get them. All structural issues are blockers, so "no structural" == safe.
    wf: Workflow | None = None
    if not structural:
        wf = import_graph(graph, trace_inputs=trace_inputs)
        findings += _check_routing(wf)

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
