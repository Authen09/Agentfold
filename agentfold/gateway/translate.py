"""Pure translation between the OpenAI chat API and agentfold's internal types.

No network, no provider — just request/response reshaping, so it is fully unit
tested. Mirrors the message-flattening already done in ``budget/smol_model.py``.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from agentfold.llm.types import LLMResponse, Message

# OpenAI roles that carry the system prompt vs. the chat turns.
_SYSTEM_ROLES = {"system", "developer"}
_ASSISTANT_ROLES = {"assistant"}
# Roles that signal a tool/function turn (no final answer to verify -> passthrough).
_TOOL_ROLES = {"tool", "function"}


def _flatten_content(content: Any) -> str:
    """Flatten OpenAI message content (str or list of parts) to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                kind = block.get("type", "text")
                if kind not in ("text", "refusal"):
                    # Refuse rather than answer without seeing what was sent.
                    raise ValueError(
                        f"unsupported content part type {kind!r}: this gateway handles text only"
                    )
                if block.get(kind):
                    parts.append(str(block[kind]))
            elif block is not None:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def openai_to_internal(
    body: dict[str, Any],
) -> tuple[str | None, list[Message], bool, str, bool]:
    """Parse an OpenAI ``/v1/chat/completions`` body.

    Returns ``(system, messages, has_tools, model_alias, stream)``:
      - ``system``: the concatenated system/developer prompts, or ``None``;
      - ``messages``: user/assistant turns as internal ``Message`` dicts;
      - ``has_tools``: the request declares tools/functions or contains a tool
        turn (the gateway passes these straight to full — nothing to verify);
      - ``model_alias``: the ``model`` field (a gateway route alias);
      - ``stream``: whether the client asked for a streamed response.
    """
    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    raw_messages = body.get("messages") or []
    if not isinstance(raw_messages, list):
        raise ValueError("'messages' must be a list")
    system_parts: list[str] = []
    turns: list[Message] = []
    has_tool_turn = False

    for msg in raw_messages:
        if not isinstance(msg, dict):
            raise ValueError("each message must be an object with 'role' and 'content'")
        role = str(msg.get("role", "user")).lower().strip()
        text = _flatten_content(msg.get("content"))
        if role in _TOOL_ROLES:
            # Preserve tool RESULTS (with their call id) so multi-turn tool
            # conversations keep their context — the provider turns these into
            # Anthropic tool_result blocks. Dropping them broke agent loops.
            has_tool_turn = True
            turns.append(
                {
                    "role": "tool",
                    "content": text,
                    "tool_call_id": msg.get("tool_call_id") or msg.get("id", ""),
                }
            )
            continue
        if role in _SYSTEM_ROLES:
            if text:
                system_parts.append(text)
            continue
        norm = "assistant" if role in _ASSISTANT_ROLES else "user"
        turn: Message = {"role": norm, "content": text}
        # Preserve an assistant turn's tool_calls so the model sees its own prior
        # tool requests on the next turn.
        if norm == "assistant" and msg.get("tool_calls"):
            turn["tool_calls"] = msg["tool_calls"]
            has_tool_turn = True
        turns.append(turn)

    has_tools = bool(body.get("tools") or body.get("functions")) or has_tool_turn
    system = "\n".join(system_parts) if system_parts else None
    alias = str(body.get("model", ""))
    stream = bool(body.get("stream", False))
    return system, turns, has_tools, alias, stream


def extract_params(body: dict[str, Any]) -> dict[str, Any]:
    """The request's generation settings, validated, as ``client.call`` kwargs.

    Only settings the client actually sent are returned. Raises ``ValueError``
    on a malformed value.
    """
    params: dict[str, Any] = {}
    max_tokens = body.get("max_completion_tokens", body.get("max_tokens"))
    if max_tokens is not None:
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("'max_tokens' must be a positive integer")
        params["max_tokens"] = max_tokens
    temperature = body.get("temperature")
    if temperature is not None:
        if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
            raise ValueError("'temperature' must be a number from 0 to 2")
        params["temperature"] = temperature
    stop = body.get("stop")
    if stop is not None:
        seqs = [stop] if isinstance(stop, str) else stop
        if not isinstance(seqs, list) or not all(isinstance(s, str) for s in seqs):
            raise ValueError("'stop' must be a string or a list of strings")
        if seqs:
            params["stop_sequences"] = seqs
    response_format = body.get("response_format")
    if response_format is not None:
        if not isinstance(response_format, dict) or not response_format.get("type"):
            raise ValueError("'response_format' must be an object with a 'type'")
        if response_format["type"] != "text":
            params["response_format"] = response_format
    return params


def extract_tools(body: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The request's ``tools`` list to forward to the model, or ``None``.

    Normalizes the legacy ``functions`` form to the ``{"type":"function",...}``
    tool form so the provider adapter sees one shape.
    """
    tools = body.get("tools")
    if isinstance(tools, list) and tools:
        return [t for t in tools if isinstance(t, dict)]
    functions = body.get("functions")
    if isinstance(functions, list) and functions:
        return [{"type": "function", "function": f} for f in functions if isinstance(f, dict)]
    return None


def extract_tool_choice(body: dict[str, Any]) -> Any:
    """The request's ``tool_choice`` (or legacy ``function_call``), or ``None``."""
    return body.get("tool_choice", body.get("function_call"))


def internal_to_openai(
    resp: LLMResponse,
    *,
    model: str,
    request_id: str | None = None,
    created: int | None = None,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    """Render an ``LLMResponse`` as an OpenAI ``chat.completion`` object.

    ``model`` is the alias the client sent (echoed back, OpenAI-style). Usage maps
    agentfold's token classes to OpenAI's: ``prompt_tokens`` counts all input
    tokens (including cache reads/writes), ``completion_tokens`` the output.
    """
    rid = request_id or f"chatcmpl-{uuid.uuid4().hex}"
    ts = created if created is not None else int(time.time())
    prompt_tokens = resp.usage.total_input
    completion_tokens = resp.usage.output_tokens

    message: dict[str, Any] = {"role": "assistant", "content": resp.text or None}
    choice_finish = resp.finish_reason or finish_reason
    if resp.tool_calls:
        message["tool_calls"] = resp.tool_calls
        choice_finish = "tool_calls"

    return {
        "id": rid,
        "object": "chat.completion",
        "created": ts,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": choice_finish,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
