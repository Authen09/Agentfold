"""SingleAgentRunner — the compiled executor (paper Section 3.2).

Runs a :class:`~agentfold.ir.Workflow` as ONE growing, cache-friendly
conversation instead of a separate call per agent:

  - a single message transcript is built up and never rewritten (append-only), so
    the provider's prompt cache is reused across steps (the stable prefix grows);
  - at each node, the node's role prompt is appended as a (user) message and one
    LLM call is made through the budgeted client with ``cache=True``;
  - the next node is chosen by applying the ORIGINAL router to the current state
    (the visible history), exactly as the source graph would;
  - a node listed in ``fallback_nodes`` is executed *separately* — an isolated,
    un-cached call whose result is merged back into the shared transcript — which
    is how uncompilable nodes (per the analyzer) are handled.

Faithfulness constraint (Proposition 1(ii), enforced by the analyzer, not here):
this reproduces the source graph's routing only when routing depends on the
visible history / input — not on private state that the original node *functions*
computed. The simulator replaces a node's function with an LLM call, so routers
that read node-produced state keys will not see them. The analyzer flags exactly
those cases as risks; compile the rest and fall back on them.

Every LLM call goes through the budgeted client, so a run that exceeds
``AGENTFOLD_MAX_USD`` stops with ``BudgetExceeded`` (PROJECT.md hard rule #3).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from agentfold.ir import AgentNode, UnsupportedGraph, Workflow
from agentfold.llm.types import Message

END = "__end__"

DEFAULT_SYSTEM = (
    "You are a single agent executing a multi-step workflow. "
    "Play each role in turn, using the shared conversation so far as context."
)


@dataclass
class Step:
    """One executed node. ``messages``/``state`` are snapshots AFTER this step."""

    node: str
    mode: str  # "compiled" | "fallback"
    output: str
    messages: list[Message] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    state: dict[str, Any]
    steps: list[Step]

    @property
    def path(self) -> list[str]:
        return [s.node for s in self.steps]


class SingleAgentRunner:
    """Executes a compiled workflow. Interface mirrors LangGraph where it can:
    ``invoke(input) -> final_state`` and ``stream(input) -> iterator of updates``.
    """

    def __init__(
        self,
        workflow: Workflow,
        client: Any,
        *,
        fallback_nodes: set[str] | list[str] | None = None,
        default_model: str = "",
        global_system: str = DEFAULT_SYSTEM,
        compaction: Callable[[list[Message]], list[Message]] | None = None,
        max_steps: int = 200,
    ) -> None:
        self.wf = workflow
        self.client = client
        self.fallback_nodes = set(fallback_nodes or ())
        self.default_model = default_model
        self.global_system = global_system
        self.compaction = compaction
        self.max_steps = max_steps
        self._pathmap: dict[str, dict[str, str]] = workflow.meta.get("router_pathmap", {})

    # --- helpers ------------------------------------------------------------

    def _model_for(self, node: AgentNode) -> str:
        model = node.model or self.default_model
        if not model:
            raise ValueError(
                f"node {node.id!r} has no model and no default_model was given"
            )
        return model

    @staticmethod
    def _render_input(payload: Any) -> str:
        if isinstance(payload, dict):
            return json.dumps(payload, sort_keys=True, default=str)
        return str(payload)

    def _role_message(self, node: AgentNode, task_prefix: str = "") -> Message:
        body = ""
        if task_prefix:
            body += f"[task]\n{task_prefix}\n\n"
        body += f"[role: {node.id}]"
        if node.system_prompt:
            body += f"\n{node.system_prompt}"
        return {"role": "user", "content": body}

    def _route(self, node_id: str, state: dict[str, Any]) -> str | None:
        """Pick the next node by applying the ORIGINAL router to ``state``."""
        for edge in self.wf.edges_from(node_id):
            if edge.router is not None:
                label = edge.router(state)
                if label is not None and not isinstance(label, str):
                    raise UnsupportedGraph(
                        f"router at {node_id!r} returned {type(label).__name__} "
                        f"({label!r:.80}), not a node label; Send / parallel fan-out "
                        "is not supported in v0.1"
                    )
                target = self._pathmap.get(node_id, {}).get(label, label)
                return None if target in (END, None) else target
            if edge.dst is not None:
                return None if edge.dst == END else edge.dst
        return None  # no outgoing edge -> terminal

    def _run_compiled(
        self, node: AgentNode, messages: list[Message], task_prefix: str = ""
    ) -> str:
        messages.append(self._role_message(node, task_prefix))
        resp = self.client.call(
            model=self._model_for(node),
            system=self.global_system,
            messages=messages,
            cache=True,
            label=f"compiled:{node.id}",
        )
        messages.append({"role": "assistant", "content": resp.text})
        return resp.text

    def _run_fallback(
        self, node: AgentNode, messages: list[Message], task_prefix: str = ""
    ) -> str:
        # Separate call: it sees the context so far (so it can do its job) but is
        # NOT cached — it re-sends the prefix at full price, which is exactly why
        # a fallback is more expensive than folding the node in. The growing
        # cached prefix is not extended by this call; only its result is merged.
        role = self._role_message(node, task_prefix)
        resp = self.client.call(
            model=self._model_for(node),
            system=self.global_system,
            messages=[*messages, role],
            cache=False,
            label=f"fallback:{node.id}",
        )
        # Merge in the SAME shape as a compiled node (role + assistant) so the
        # shared transcript stays valid user/assistant-alternating for providers
        # that require it, and later steps can cache over it.
        messages.append(role)
        messages.append({"role": "assistant", "content": resp.text})
        return resp.text

    # --- execution ----------------------------------------------------------

    def _steps(self, input: Any) -> Iterator[Step]:
        state: dict[str, Any] = dict(input) if isinstance(input, dict) else {"input": input}
        messages: list[Message] = []
        # The task input is shown to the model once, in the first node's message,
        # so the conversation actually depends on the input (and distinct inputs
        # produce distinct transcripts — which keeps a bench's per-example cache
        # cold rather than reusing a prior example's identical prefix).
        task_prefix = self._render_input(input)
        current: str | None = self.wf.entry
        n = 0
        while current is not None:
            if n >= self.max_steps:
                raise RuntimeError(
                    f"max_steps ({self.max_steps}) exceeded at {current!r}; "
                    "possible non-terminating loop"
                )
            if current not in self.wf.nodes:
                raise KeyError(f"route led to undefined node {current!r}")
            node = self.wf.nodes[current]
            prefix = task_prefix if n == 0 else ""
            if current in self.fallback_nodes:
                out = self._run_fallback(node, messages, prefix)
                mode = "fallback"
            else:
                out = self._run_compiled(node, messages, prefix)
                mode = "compiled"
            state[current] = out
            if self.compaction is not None:
                messages = self.compaction(messages)
            n += 1
            yield Step(
                node=current,
                mode=mode,
                output=out,
                messages=list(messages),
                state=dict(state),
            )
            current = self._route(current, state)

    def run(self, input: Any) -> RunResult:
        steps = list(self._steps(input))
        if steps:
            final = steps[-1].state
        else:
            final = dict(input) if isinstance(input, dict) else {"input": input}
        return RunResult(state=final, steps=steps)

    def stream(self, input: Any) -> Iterator[dict[str, Any]]:
        for step in self._steps(input):
            yield {step.node: {"output": step.output, "mode": step.mode}}

    def invoke(self, input: Any) -> dict[str, Any]:
        return self.run(input).state
