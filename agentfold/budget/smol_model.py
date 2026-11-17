"""Adapter: drive a smolagents agent through agentfold's ``BudgetedClient``.

BUDGET_PROJECT.md hard rule #2 — *every* LLM call (orchestrator, tool-LLM, agent)
goes through ``BudgetedClient`` and is logged; the per-query budget B is the hard
backstop. We adopt smolagents as the GAIA harness (board: adopt, don't build), but we
do NOT let it talk to a provider directly: its model calls are routed here so each one
is metered against B and recorded to ``runs/*.jsonl``.

Design: the metered core (message translation + the budgeted call) is a plain,
smolagents-free function tested offline with ``FakeLLM``. The thin smolagents ``Model``
subclass is built lazily in ``make_budgeted_model`` so importing this module (and
running the test suite) never requires smolagents to be installed.

When cumulative spend would exceed B, ``BudgetedClient`` raises ``BudgetExceeded`` from
inside ``generate``; smolagents surfaces it and the run stops. Cumulative spend can
therefore never exceed B (the board's hard invariant), with the client as the backstop.
"""

from __future__ import annotations

from typing import Any

from agentfold.llm.client import BudgetedClient
from agentfold.llm.types import LLMResponse, Message

# smolagents message roles that are really the "system" prompt vs the chat turns.
_SYSTEM_ROLES = {"system"}
_ASSISTANT_ROLES = {"assistant", "tool-call", "tool_call"}
# everything else (user, tool-response, tool_response, ...) is a user turn.


def _role_of(msg: Any) -> str:
    """Extract a plain lowercase role string from a smolagents message or dict."""
    role = getattr(msg, "role", None)
    if role is None and isinstance(msg, dict):
        role = msg.get("role")
    # smolagents MessageRole is a str Enum, so .value or str() both work.
    role = getattr(role, "value", role)
    return str(role).lower().strip()


def _text_of(msg: Any) -> str:
    """Flatten a message's content to plain text (handles block-list content)."""
    content = getattr(msg, "content", None)
    if content is None and isinstance(msg, dict):
        content = msg.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type", "text") == "text" and block.get("text"):
                    parts.append(str(block["text"]))
            elif block is not None:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def to_provider_messages(smol_messages: Any) -> tuple[str | None, list[Message]]:
    """Translate smolagents messages -> (system_prompt, alternating user/assistant msgs).

    System turns are concatenated into the ``system`` string (Anthropic keeps system
    separate). Consecutive same-role turns are merged so the result strictly alternates
    (providers reject two user or two assistant messages in a row).
    """
    system_parts: list[str] = []
    turns: list[Message] = []
    for msg in smol_messages:
        role = _role_of(msg)
        text = _text_of(msg)
        if role in _SYSTEM_ROLES:
            if text:
                system_parts.append(text)
            continue
        norm = "assistant" if role in _ASSISTANT_ROLES else "user"
        if turns and turns[-1]["role"] == norm:
            # merge consecutive same-role turns
            joined = (turns[-1]["content"] + "\n" + text) if text else turns[-1]["content"]
            turns[-1]["content"] = joined
        else:
            turns.append({"role": norm, "content": text})
    system = "\n\n".join(system_parts) if system_parts else None
    return system, turns


def budgeted_generate(
    client: BudgetedClient,
    model_id: str,
    smol_messages: Any,
    *,
    label: str = "budget:smol",
    stop_sequences: list[str] | None = None,
) -> LLMResponse:
    """Metered core: translate messages and make one budgeted provider call.

    ``stop_sequences`` (smolagents' code-block terminators) are forwarded so the
    model stops cleanly at the end of a tool/code block instead of running on and
    hallucinating the observation — which both wastes output tokens and corrupts
    the agent transcript. Raises ``BudgetExceeded`` (from the client) if the call
    would push spend over B. smolagents-free and testable with a Fake provider.
    """
    system, turns = to_provider_messages(smol_messages)
    return client.call(
        model=model_id, messages=turns, system=system, label=label,
        stop_sequences=stop_sequences,
    )


def make_budgeted_model(
    client: BudgetedClient,
    model_id: str,
    *,
    label: str = "budget:smol",
) -> Any:
    """Build a smolagents ``Model`` that routes every call through ``client``.

    Imported lazily: smolagents is only needed to actually run the GAIA harness, never
    to import this module or run the test suite.
    """
    from smolagents.models import ChatMessage, MessageRole, Model, TokenUsage

    class BudgetedSmolModel(Model):
        def generate(  # noqa: D102
            self,
            messages: Any,
            stop_sequences: Any = None,
            response_format: Any = None,
            tools_to_call_from: Any = None,
            **kwargs: Any,
        ) -> Any:
            stop = list(stop_sequences) if stop_sequences else None
            resp = budgeted_generate(
                client, model_id, messages, label=label, stop_sequences=stop
            )
            return ChatMessage(
                role=MessageRole.ASSISTANT,
                content=resp.text,
                token_usage=TokenUsage(
                    input_tokens=resp.usage.total_input,
                    output_tokens=resp.usage.output_tokens,
                ),
            )

    return BudgetedSmolModel()
