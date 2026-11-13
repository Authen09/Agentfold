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
    unknown = set(fallback_nodes or ()) - set(workflow.nodes)
    if unknown:
        raise ValueError(f"fallback_nodes names unknown node(s): {sorted(unknown)}")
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
    nodes. Raises if the report has no importable workflow (a hard blocker)."""
    if report.workflow is None:
        raise ValueError(
            "cannot compile: the graph is not importable "
            f"(verdict {report.verdict}); see report.findings"
        )
    kwargs.setdefault("fallback_nodes", report.fallback_nodes)
    return compile(report.workflow, client, **kwargs)
