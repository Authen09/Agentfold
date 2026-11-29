"""compile() — turn a Workflow IR into a runnable SingleAgentRunner.

Thin on purpose: the execution model lives in :mod:`agentfold.runtime`. This
wires a workflow to the budgeted client and selects which nodes compile into the
shared conversation versus falling back to separate calls.

``fallback_nodes`` can be passed explicitly or derived from the analyzer's report
via :func:`compile_from_analysis`, so selective compilation (compile the safe
regions, fall back on the rest) is one call.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from agentfold.ir import Workflow
from agentfold.llm.types import Message
from agentfold.runtime import DEFAULT_SYSTEM, SingleAgentRunner


def compile(
    workflow: Workflow,
    client: Any,
    *,
    fallback_nodes: set[str] | list[str] | None = None,
    default_model: str = "",
    global_system: str = DEFAULT_SYSTEM,
    compaction: Callable[[list[Message]], list[Message]] | None = None,
    max_steps: int = 200,
) -> SingleAgentRunner:
    """Compile ``workflow`` into a :class:`SingleAgentRunner`.

    ``client`` is the budgeted LLM client every step runs through. Nodes in
    ``fallback_nodes`` run as separate, un-cached calls; the rest fold into one
    growing cached conversation.
    """
    workflow.validate()
    interrupts = workflow.meta.get("interrupt_nodes")
    if interrupts:
        raise ValueError(
            f"cannot compile: the graph pauses for human approval at {interrupts}, "
            "and the compiled runner would skip that step"
        )
    fb = set(fallback_nodes or ())
    unknown = fb - set(workflow.nodes)
    if unknown:
        raise ValueError(f"fallback_nodes names unknown node(s): {sorted(unknown)}")

    # Enforce Proposition 1's same-model rule for the COMPILED nodes (the ones
    # folded into one conversation). Nodes with a divergent model must be marked
    # as fallbacks (they run as their own calls). Checked here, not just advised
    # by the analyzer, so a direct compile() cannot silently mix models.
    resolved = {nid: (n.model or default_model) for nid, n in workflow.nodes.items()}
    missing = sorted(nid for nid, m in resolved.items() if not m)
    if missing:
        raise ValueError(
            f"node(s) {missing} have no model and no default_model; "
            "pass default_model= to set one"
        )
    models = sorted({resolved[nid] for nid in workflow.nodes if nid not in fb})
    if len(models) > 1:
        raise ValueError(
            f"compiled nodes use multiple models {models}; Proposition 1 requires "
            "one shared model — mark the divergent node(s) as fallback_nodes, or "
            "run `analyze` to see them"
        )
    return SingleAgentRunner(
        workflow,
        client,
        fallback_nodes=fallback_nodes,
        default_model=default_model,
        global_system=global_system,
        compaction=compaction,
        max_steps=max_steps,
    )


def compile_from_analysis(
    report: Any,
    client: Any,
    **kwargs: Any,
) -> SingleAgentRunner:
    """Compile using an :class:`AnalysisReport`, falling back on its implicated
    nodes. Raises if the report has no importable workflow, or the graph has a
    human-in-the-loop step (running it as a fallback would not pause)."""
    human = [f for f in report.findings if f.code in ("human_in_loop", "dynamic_interrupt")]
    if human:
        raise ValueError(f"cannot compile: human-in-the-loop step: {human[0].message}")
    if report.workflow is None:
        raise ValueError(
            "cannot compile: the graph is not importable "
            f"(verdict {report.verdict}); see report.findings"
        )
    kwargs.setdefault("fallback_nodes", report.fallback_nodes)
    return compile(report.workflow, client, **kwargs)
