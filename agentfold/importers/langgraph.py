"""LangGraph -> agentfold IR.

Reads a compiled LangGraph app (or an uncompiled ``StateGraph`` builder) and
produces a :class:`~agentfold.ir.Workflow`. We read LangGraph's own builder
structures — ``builder.nodes``, ``builder.edges``, ``builder.branches``,
``builder.waiting_edges`` — rather than re-parsing source, so the IR reflects
exactly what the graph was built to do.

Honesty rules (PROJECT.md):
  - Constructs the IR cannot represent raise :class:`UnsupportedGraph` with a
    message naming the node(s). We never silently drop structure.
  - A conditional edge's ``targets`` is filled only from evidence: the graph's
    own path map (``"static"``) or observed runs (``"traced"``). When neither is
    available the targets are left empty and flagged ``"unknown"`` — never
    guessed.

What raises UnsupportedGraph in v0.1:
  - multi-source fan-in (``builder.waiting_edges``) — IR ``Edge`` has one source;
  - unconditional fan-out (a node with >=2 plain out-edges to real nodes) —
    parallel branches are a non-goal;
  - a missing or ambiguous (conditional / fan-out) entry point;
  - a node that is itself a compiled subgraph;
  - a node using ``Command(goto=...)`` dynamic routing *with type hints*
    (``spec.ends`` is populated by LangGraph).

Terminal nodes and one blind spot:
  - A node with no outgoing edge is treated as an implicit finish (LangGraph
    terminates it at END); it is recorded in ``finish`` and listed in
    ``meta["implicit_finish"]``, never silently dropped.
  - The single construct this importer cannot see is a ``Command(goto=...)``
    node written *without* a return type hint: LangGraph records neither edges
    nor ``spec.ends`` for it, so by static inspection it is indistinguishable
    from a true terminal and is imported as an (implicit) finish. The fix on the
    user's side is a typed return (``-> Command[Literal[...]]``), which we then
    correctly refuse.
"""

from __future__ import annotations

import importlib
from typing import Any

from agentfold.ir import AgentNode, Edge, ToolSpec, UnsupportedGraph, Workflow
from agentfold.trace import trace_runs

_START = "__start__"
_END = "__end__"


def load_graph(spec: str) -> Any:
    """Resolve a ``"module.path:attr"`` string to the graph object it names."""
    if ":" not in spec:
        raise ValueError(f"graph spec must be 'module:attr', got {spec!r}")
    module_name, attr = spec.split(":", 1)
    module = importlib.import_module(module_name)
    obj = getattr(module, attr)
    return obj() if callable(obj) and not _is_graph(obj) else obj


def _is_graph(obj: Any) -> bool:
    return hasattr(obj, "builder") or (
        hasattr(obj, "nodes") and hasattr(obj, "branches") and hasattr(obj, "edges")
    )


def _builder(app: Any) -> Any:
    """Return the StateGraph builder for a compiled app or a raw builder."""
    builder = getattr(app, "builder", app)
    if not (hasattr(builder, "nodes") and hasattr(builder, "edges")):
        raise TypeError(
            "expected a compiled LangGraph app or StateGraph builder; "
            f"got {type(app).__name__}"
        )
    return builder


def _compiled_app(app: Any, builder: Any) -> Any:
    """Something with ``.stream`` for tracing — compile the builder if needed."""
    if hasattr(app, "stream"):
        return app
    return builder.compile()


def _coerce_tools(raw: Any) -> list[ToolSpec]:
    tools: list[ToolSpec] = []
    for item in raw or []:
        if isinstance(item, ToolSpec):
            tools.append(item)
        elif callable(item):
            tools.append(ToolSpec(name=getattr(item, "__name__", "tool"), fn=item))
        else:
            raise UnsupportedGraph(
                f"node tool entry {item!r} is neither a ToolSpec nor a callable"
            )
    return tools


def _node_from_spec(node_id: str, spec: Any) -> tuple[AgentNode, Any]:
    """Build an AgentNode from a LangGraph node spec.

    LangGraph nodes are arbitrary callables, not necessarily LLM agents, so
    ``model``/``system_prompt`` are best-effort: taken from ``add_node(...,
    metadata=...)`` when the author provided them, otherwise left empty (unknown)
    rather than guessed. The live runnable is returned separately to be stashed
    in ``Workflow.meta`` (keeping the IR contract fields unchanged).
    """
    meta = getattr(spec, "metadata", None) or {}
    node = AgentNode(
        id=node_id,
        model=str(meta.get("model", "")),
        system_prompt=str(meta.get("system_prompt", "")),
        tools=_coerce_tools(meta.get("tools")),
        temperature=meta.get("temperature"),
    )
    return node, getattr(spec, "runnable", None)


def _check_node_supported(node_id: str, spec: Any) -> None:
    runnable = getattr(spec, "runnable", None)
    # A node whose runnable is itself a compiled graph (subgraph) is out of scope.
    if runnable is not None and (
        hasattr(runnable, "builder") or type(runnable).__name__ == "CompiledStateGraph"
    ):
        raise UnsupportedGraph(
            f"node {node_id!r} is a subgraph (compiled graph as a node); "
            "nested graphs are not supported in v0.1"
        )
    ends = getattr(spec, "ends", None)
    if ends:
        raise UnsupportedGraph(
            f"node {node_id!r} uses Command(goto=...) dynamic routing "
            f"(declared targets {tuple(ends)!r}); not supported in v0.1"
        )


def _router_fn(branchspec: Any) -> Any:
    path = getattr(branchspec, "path", None)
    return getattr(path, "func", path)


def import_graph(app: Any, *, trace_inputs: list[Any] | None = None) -> Workflow:
    """Import a LangGraph graph into an agentfold :class:`Workflow`.

    ``trace_inputs`` (optional) are real inputs used to discover the possible
    targets of conditional edges that have no static path map. Without them,
    such edges are flagged ``"unknown"`` with empty targets.
    """
    builder = _builder(app)

    # --- refuse multi-source fan-in up front -------------------------------
    waiting = getattr(builder, "waiting_edges", None)
    if waiting:
        sample = sorted(tuple(srcs) for srcs, _ in waiting)
        raise UnsupportedGraph(
            f"multi-source fan-in is not supported (waiting edges: {sample}); "
            "the IR represents one source per edge"
        )

    # --- nodes -------------------------------------------------------------
    nodes: dict[str, AgentNode] = {}
    runnables: dict[str, Any] = {}
    for node_id, spec in builder.nodes.items():
        _check_node_supported(node_id, spec)
        node, runnable = _node_from_spec(node_id, spec)
        nodes[node_id] = node
        runnables[node_id] = runnable

    # --- partition raw edges -----------------------------------------------
    plain_out: dict[str, list[str]] = {}
    entry_targets: list[str] = []
    finish: set[str] = set()
    for src, dst in builder.edges:
        if src == _START:
            entry_targets.append(dst)
            continue
        if dst == _END:
            finish.add(src)
            continue
        plain_out.setdefault(src, []).append(dst)

    # --- entry -------------------------------------------------------------
    if _START in getattr(builder, "branches", {}):
        raise UnsupportedGraph(
            "conditional entry point (set_conditional_entry_point) is not "
            "supported in v0.1; the IR has a single entry node"
        )
    if not entry_targets:
        raise UnsupportedGraph("graph has no entry edge from START")
    if len(entry_targets) > 1:
        raise UnsupportedGraph(
            f"entry fans out to multiple nodes {sorted(entry_targets)}; "
            "parallel entry is a non-goal in v0.1"
        )
    entry = entry_targets[0]

    # --- fan-out refusal ---------------------------------------------------
    for src, dsts in plain_out.items():
        if len(dsts) > 1:
            raise UnsupportedGraph(
                f"node {src!r} fans out unconditionally to {sorted(dsts)}; "
                "parallel fan-out is a non-goal in v0.1 (use conditional edges)"
            )

    edges: list[Edge] = []
    for src, dsts in plain_out.items():
        edges.append(Edge(src=src, dst=dsts[0]))

    # --- conditional edges (branches) --------------------------------------
    provenance: dict[str, str] = {}
    branches = getattr(builder, "branches", {})
    compiled_for_trace: Any = None
    trace = None

    for src, named in branches.items():
        if len(named) > 1:
            raise UnsupportedGraph(
                f"node {src!r} has multiple routers {sorted(named)}; "
                "a single conditional edge per node is supported in v0.1"
            )
        (branchspec,) = named.values()
        router = _router_fn(branchspec)
        ends = getattr(branchspec, "ends", None)

        if isinstance(ends, dict) and ends:
            targets = [t for t in ends.values() if t != _END]
            if _END in ends.values():
                finish.add(src)
            provenance[src] = "static"
        else:
            # No static path map: discover targets from real runs, if we can.
            if trace_inputs:
                if trace is None:
                    compiled_for_trace = _compiled_app(app, builder)
                    trace = trace_runs(compiled_for_trace, trace_inputs)
                observed = trace.successors(src)
                targets = [t for t in observed if t != _END]
                if _END in observed:
                    finish.add(src)
                provenance[src] = "traced" if observed else "unknown"
            else:
                targets = []
                provenance[src] = "unknown"

        edges.append(Edge(src=src, dst=None, router=router, targets=targets))

    # A node with no outgoing edge (static or conditional) is not dropped:
    # LangGraph terminates such a node implicitly at END, so we record it as a
    # finish node rather than silently leaving its control flow unaccounted for.
    # (A Command(goto) node WITH type hints is refused earlier via spec.ends; an
    # UN-hinted Command router is indistinguishable from a true terminal by
    # static inspection — LangGraph records nothing about it — and is the one
    # construct this importer cannot see. Typed Command returns are detectable.)
    routed = {e.src for e in edges}
    implicit_finish = sorted(
        nid for nid in nodes if nid not in routed and nid not in finish
    )
    finish.update(implicit_finish)

    wf = Workflow(
        nodes=nodes,
        edges=edges,
        entry=entry,
        finish=sorted(finish),
        meta={
            "source": "langgraph",
            "node_runnables": runnables,
            "router_provenance": provenance,
        },
    )
    if implicit_finish:
        wf.meta["implicit_finish"] = implicit_finish
    if trace is not None and trace.errors:
        wf.meta["trace_errors"] = trace.errors
    wf.validate()
    return wf
