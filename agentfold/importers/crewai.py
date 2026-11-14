"""CrewAI -> agentfold IR (sequential crews).

Maps a CrewAI ``Crew`` to a :class:`~agentfold.ir.Workflow`: each task becomes a
node (its agent supplies the model + role/goal/backstory, the task supplies the
instruction), and a sequential process becomes a linear chain of edges.

Duck-typed on purpose: this module never imports ``crewai``. It reads attributes
off the passed crew object, so it adds no dependency to agentfold and stays
importable (and type-checkable) even where CrewAI isn't installed. Install the
``crewai`` extra to build a real crew to pass in.

Scope (v0.1): the **sequential** process. Hierarchical crews (a manager delegates
dynamically) and task-``context`` DAGs are refused with a clear message rather
than silently flattened — the same honesty rule as the LangGraph importer. As
with LangGraph, distinct per-agent models are recorded, not refused here; the
analyzer flags multi-model.
"""

from __future__ import annotations

from typing import Any

from agentfold.ir import AgentNode, Edge, ToolSpec, UnsupportedGraph, Workflow


def _model_of(agent: Any) -> str:
    llm = getattr(agent, "llm", None)
    if isinstance(llm, str):
        return llm
    for attr in ("model", "model_name"):
        val = getattr(llm, attr, None)
        if isinstance(val, str) and val:
            return val
    return ""


def _system_prompt(agent: Any, task: Any) -> str:
    parts: list[str] = []
    for label, attr, obj in [
        ("Role", "role", agent),
        ("Goal", "goal", agent),
        ("Backstory", "backstory", agent),
        ("Task", "description", task),
        ("Expected output", "expected_output", task),
    ]:
        val = getattr(obj, attr, None)
        if isinstance(val, str) and val.strip():
            parts.append(f"{label}: {val.strip()}")
    return "\n".join(parts)


def _tools(agent: Any, task: Any) -> list[ToolSpec]:
    specs: list[ToolSpec] = []
    raw = list(getattr(agent, "tools", None) or []) + list(getattr(task, "tools", None) or [])
    for t in raw:
        name = getattr(t, "name", None) or getattr(t, "__name__", None) or "tool"
        fn = t if callable(t) else (getattr(t, "run", None) or getattr(t, "_run", None))
        if fn is None:
            continue
        # CrewAI tool determinism is not declared -> unknown (a risk, not a guess).
        specs.append(ToolSpec(name=str(name), fn=fn, deterministic=None))
    return specs


def _process_name(crew: Any) -> str:
    process = getattr(crew, "process", None)
    if process is None:
        return "sequential"  # CrewAI's default
    return str(getattr(process, "value", process))


def import_crew(crew: Any) -> Workflow:
    """Import a CrewAI ``Crew`` into an agentfold :class:`Workflow`."""
    pname = _process_name(crew)
    if pname != "sequential":
        raise UnsupportedGraph(
            f"CrewAI process {pname!r} is not supported in v0.1 (only 'sequential'); "
            "a hierarchical manager routes dynamically and cannot be folded"
        )

    tasks = list(getattr(crew, "tasks", None) or [])
    if not tasks:
        raise UnsupportedGraph("crew has no tasks to import")

    nodes: dict[str, AgentNode] = {}
    order: list[str] = []
    for i, task in enumerate(tasks):
        if getattr(task, "context", None) not in (None, "NOT_SPECIFIED") and isinstance(
            getattr(task, "context", None), list
        ):
            raise UnsupportedGraph(
                f"task {i} declares an explicit context (a task DAG); v0.1 supports "
                "a straight sequential chain only"
            )
        agent = getattr(task, "agent", None)
        base = getattr(task, "name", None) or f"task{i}"
        nid = str(base)
        k = 1
        while nid in nodes:
            nid = f"{base}_{k}"
            k += 1
        nodes[nid] = AgentNode(
            id=nid,
            model=_model_of(agent),
            system_prompt=_system_prompt(agent, task),
            tools=_tools(agent, task),
        )
        order.append(nid)

    edges = [Edge(src=order[i], dst=order[i + 1]) for i in range(len(order) - 1)]
    wf = Workflow(
        nodes=nodes,
        edges=edges,
        entry=order[0],
        finish=[order[-1]],
        meta={"source": "crewai", "process": pname},
    )
    wf.validate()
    return wf
