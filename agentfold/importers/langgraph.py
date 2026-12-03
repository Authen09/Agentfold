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
    guessed. Traced edges also carry coverage in ``meta["router_coverage"]``.
  - A node's ``model`` is best-effort and flagged in ``meta["model_provenance"]``:
    from ``add_node(metadata=...)`` (``"metadata"``), else a model id found bound
    in the node's closure/partial (``"closure"``), else empty (``"unknown"``).
    ``system_prompt`` is read from metadata only (a bare closure string is not
    safely identifiable, so it is not guessed).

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

import functools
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


def _iter_closure_values(runnable: Any) -> list[Any]:
    """Values bound in a node callable's closure / partial, best-effort.

    Real graphs bind their chat model inside the node function (a closure) or via
    ``functools.partial``; this surfaces those bound objects so we can look for a
    model id among them. It never executes anything.
    """
    values: list[Any] = []
    fn = getattr(runnable, "func", None)
    fn = fn if callable(fn) else (runnable if callable(runnable) else None)
    seen: set[int] = set()
    stack = [fn]
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, functools.partial):
            values.extend(obj.args)
            values.extend(obj.keywords.values())
            stack.append(obj.func)
            continue
        for cell in getattr(obj, "__closure__", None) or ():
            try:
                values.append(cell.cell_contents)
            except ValueError:  # cell not yet populated
                continue
    return values


def _model_id_of(value: Any) -> str:
    """Return a string model id if ``value`` looks like a chat model, else ''."""
    for attr in ("model", "model_name"):
        m = getattr(value, attr, None)
        if isinstance(m, str) and m:
            return m
    return ""


def _extract_model_from_closure(runnable: Any) -> str:
    """Best-effort model id bound inside the node (empty if none found)."""
    if runnable is None:
        return ""
    for value in _iter_closure_values(runnable):
        model = _model_id_of(value)
        if model:
            return model
    return ""


def _node_from_spec(node_id: str, spec: Any) -> tuple[AgentNode, Any, str]:
    """Build an AgentNode from a LangGraph node spec.

    LangGraph nodes are arbitrary callables, not necessarily LLM agents, so
    ``model``/``system_prompt`` are best-effort and never guessed:
      1. ``add_node(..., metadata={"model": ...})`` if the author provided it
         (provenance ``"metadata"``);
      2. otherwise a model id found bound in the node's closure/partial
         (provenance ``"closure"`` — reliable enough to surface, fragile enough
         to flag);
      3. otherwise empty string (provenance ``"unknown"``).

    ``system_prompt`` is taken from metadata only: a bare string in a closure is
    not safely distinguishable from any other config, so we do not guess it. The
    live runnable and the model provenance are returned separately to be stashed
    in ``Workflow.meta`` (keeping the IR contract fields unchanged).
    """
    meta = getattr(spec, "metadata", None) or {}
    runnable = getattr(spec, "runnable", None)

    if "model" in meta and str(meta["model"]):
        model, model_prov = str(meta["model"]), "metadata"
    else:
        closure_model = _extract_model_from_closure(runnable)
        model, model_prov = closure_model, ("closure" if closure_model else "unknown")

    node = AgentNode(
        id=node_id,
        model=model,
        system_prompt=str(meta.get("system_prompt", "")),
        tools=_coerce_tools(meta.get("tools")),
        temperature=meta.get("temperature"),
    )
    return node, runnable, model_prov


def builder_of(app: Any) -> Any:
    """Public accessor for the StateGraph builder of a compiled app or builder."""
    return _builder(app)


def structural_issues(builder: Any) -> list[tuple[str, str, str]]:
    """Every construct the IR cannot represent, as ``(code, proposition, message)``.

    Single source of truth for structural refusals: :func:`import_graph` raises on
    the first, while the analyzer reports them all. Reads the builder only; never
    raises. ``proposition`` is ``"structure"`` or ``"ii_routing"`` so the analyzer
    can tag findings without re-deriving them from message text.
    """
    issues: list[tuple[str, str, str]] = []

    waiting = getattr(builder, "waiting_edges", None)
    if waiting:
        sample = sorted(tuple(srcs) for srcs, _ in waiting)
        issues.append(
            (
                "fan_in",
                "structure",
                f"multi-source fan-in is not supported (waiting edges: {sample}); "
                "the IR represents one source per edge",
            )
        )

    for node_id, spec in builder.nodes.items():
        runnable = getattr(spec, "runnable", None)
        if runnable is not None and (
            hasattr(runnable, "builder")
            or type(runnable).__name__ == "CompiledStateGraph"
        ):
            issues.append(
                (
                    "subgraph",
                    "structure",
                    f"node {node_id!r} is a subgraph (compiled graph as a node); "
                    "nested graphs are not supported in v0.1",
                )
            )
        if getattr(spec, "ends", None):
            issues.append(
                (
                    "command_goto",
                    "ii_routing",
                    f"node {node_id!r} uses Command(goto=...) dynamic routing "
                    f"(declared targets {tuple(spec.ends)!r}); not supported in v0.1",
                )
            )

    branches = getattr(builder, "branches", {})
    if _START in branches:
        issues.append(
            (
                "conditional_entry",
                "ii_routing",
                "conditional entry point (set_conditional_entry_point) is not "
                "supported in v0.1; the IR has a single entry node",
            )
        )

    entry_targets = [dst for src, dst in builder.edges if src == _START]
    if not entry_targets:
        issues.append(("no_entry", "structure", "graph has no entry edge from START"))
    elif len(entry_targets) > 1:
        issues.append(
            (
                "fan_out",
                "structure",
                f"entry fans out to multiple nodes {sorted(entry_targets)}; "
                "parallel entry is a non-goal in v0.1",
            )
        )

    plain_out: dict[str, list[str]] = {}
    for src, dst in builder.edges:
        if src != _START and dst != _END:
            plain_out.setdefault(src, []).append(dst)
    for src, dsts in plain_out.items():
        if len(dsts) > 1:
            issues.append(
                (
                    "fan_out",
                    "structure",
                    f"node {src!r} fans out unconditionally to {sorted(dsts)}; "
                    "parallel fan-out is a non-goal in v0.1 (use conditional edges)",
                )
            )

    for src, named in branches.items():
        if src != _START and len(named) > 1:
            issues.append(
                (
                    "multiple_routers",
                    "ii_routing",
                    f"node {src!r} has multiple routers {sorted(named)}; "
                    "a single conditional edge per node is supported in v0.1",
                )
            )

    for src, named in branches.items():
        if src == _START:
            continue
        if src in plain_out:
            issues.append(
                (
                    "fan_out",
                    "structure",
                    f"node {src!r} has both a plain edge to {sorted(plain_out[src])} and a "
                    "conditional edge; LangGraph runs them in parallel, which is a non-goal",
                )
            )
        if any(_references_send(_router_fn(b)) for b in named.values()):
            issues.append(
                (
                    "send_fanout",
                    "structure",
                    f"node {src!r} has a router that uses Send (map-reduce fan-out); "
                    "parallel fan-out is a non-goal in v0.1",
                )
            )
        if any(_router_fn(b) is None for b in named.values()):
            issues.append(
                (
                    "async_router",
                    "ii_routing",
                    f"node {src!r} has an async router; only synchronous routers are supported",
                )
            )

    return issues


def _references_send(fn: Any) -> bool:
    """Best-effort: does this router's code name ``Send``?

    Walks nested code objects too (comprehensions and inner lambdas are separate
    code objects on Python 3.11). A router that hides ``Send`` behind a helper is
    not caught here; the runtime refuses its non-string return value instead.
    """
    code = getattr(fn, "__code__", None)
    stack = [code] if code is not None else []
    while stack:
        c = stack.pop()
        if "Send" in c.co_names or "Send" in c.co_freevars:
            return True
        stack.extend(k for k in c.co_consts if hasattr(k, "co_names"))
    return False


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

    # --- refuse unrepresentable structure (single source of truth) ---------
    issues = structural_issues(builder)
    if issues:
        raise UnsupportedGraph(issues[0][2])

    # --- nodes -------------------------------------------------------------
    nodes: dict[str, AgentNode] = {}
    runnables: dict[str, Any] = {}
    model_provenance: dict[str, str] = {}
    for node_id, spec in builder.nodes.items():
        node, runnable, model_prov = _node_from_spec(node_id, spec)
        nodes[node_id] = node
        runnables[node_id] = runnable
        model_provenance[node_id] = model_prov

    # --- partition raw edges (structure already validated above) -----------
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

    entry = entry_targets[0]  # exactly one, guaranteed by structural_issues

    edges: list[Edge] = []
    for src, dsts in plain_out.items():
        edges.append(Edge(src=src, dst=dsts[0]))

    # --- conditional edges (branches) --------------------------------------
    provenance: dict[str, str] = {}
    coverage: dict[str, dict[str, Any]] = {}
    pathmap: dict[str, dict[str, str]] = {}
    branches = getattr(builder, "branches", {})
    compiled_for_trace: Any = None
    trace = None

    for src, named in branches.items():
        # at most one router per node, guaranteed by structural_issues()
        (branchspec,) = named.values()
        router = _router_fn(branchspec)
        ends = getattr(branchspec, "ends", None)

        if isinstance(ends, dict) and ends:
            targets = [t for t in ends.values() if t != _END]
            if _END in ends.values():
                finish.add(src)
            provenance[src] = "static"
            # Keep the router's label->node map so the runtime can resolve the
            # router's return value (a path-map key) to the actual target node.
            pathmap[src] = dict(ends)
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
                # Record coverage so a "traced" edge is interpretable: how many
                # runs backed it and how often each target was seen. Targets
                # observed only rarely (or a branch never taken) are a signal the
                # sample may be incomplete — not proof the set is closed.
                coverage[src] = {
                    "runs_ok": trace.n_ok,
                    "runs_submitted": trace.n_inputs,
                    "target_counts": trace.coverage(src),
                }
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
            "model_provenance": model_provenance,
        },
    )
    if coverage:
        wf.meta["router_coverage"] = coverage
    if pathmap:
        wf.meta["router_pathmap"] = pathmap
    if implicit_finish:
        wf.meta["implicit_finish"] = implicit_finish
    interrupts = sorted(
        set(getattr(app, "interrupt_before_nodes", None) or [])
        | set(getattr(app, "interrupt_after_nodes", None) or [])
    )
    if interrupts:
        wf.meta["interrupt_nodes"] = interrupts
    if trace is not None and trace.errors:
        wf.meta["trace_errors"] = trace.errors
    wf.validate()
    return wf
