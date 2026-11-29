"""Anthropic provider adapter.

Wraps the official ``anthropic`` SDK behind the ``Provider`` protocol. The SDK is
imported lazily inside ``__init__`` so this module (and the whole package) can be
imported, type-checked, and tested with no SDK installed and no API key present —
only constructing an ``AnthropicProvider`` requires them.

Caching: when ``cache=True`` we set top-level ``cache_control`` ({"type":
"ephemeral"}), which caches the last cacheable block of the request. For an
append-only growing conversation the breakpoint moves to the new end each turn,
so the prior prefix is a cache hit — the single-conversation win Phase 1
measures. The same flag on the separate-agent-calls baseline is fair: its
prefixes differ between agents, so it simply gets fewer hits.

The API key is read from the environment by the SDK (ANTHROPIC_API_KEY); this
adapter never takes, stores, or logs a key.
"""

from __future__ import annotations

import json
from typing import Any

from .types import LLMResponse, Message, UnsupportedRequest, Usage

# OpenAI stop-reason -> OpenAI finish_reason (Anthropic uses different names).
_FINISH = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
}


def _finish_reason(stop_reason: str | None) -> str:
    return _FINISH.get(stop_reason or "", "stop")


def _openai_tools_to_anthropic(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate OpenAI ``{"type":"function","function":{...}}`` tool specs to
    Anthropic ``{"name","description","input_schema"}``. Non-function tools and
    malformed entries are skipped (the gateway still routes the turn to full)."""
    out: list[dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function", t)
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        spec: dict[str, Any] = {"name": fn["name"]}
        if fn.get("description"):
            spec["description"] = fn["description"]
        spec["input_schema"] = fn.get("parameters") or {"type": "object", "properties": {}}
        out.append(spec)
    return out


def _openai_tool_choice_to_anthropic(tool_choice: Any) -> dict[str, Any] | None:
    """Translate OpenAI ``tool_choice`` to Anthropic's. ``None``/``"auto"`` ->
    Anthropic default (omit); ``"required"`` -> any; a named function -> that tool.
    ``"none"`` is best-effort left as default (model may still answer directly)."""
    if tool_choice is None or tool_choice == "auto" or tool_choice == "none":
        return None
    if tool_choice == "required":
        return {"type": "any"}
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function", tool_choice)
        if isinstance(fn, dict) and fn.get("name"):
            return {"type": "tool", "name": fn["name"]}
    return None


def _text_of_content(content: Any) -> str:
    """Flatten OpenAI message content (str or list of parts) to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts = []
        for b in content:
            if isinstance(b, dict) and b.get("type", "text") == "text" and b.get("text"):
                parts.append(str(b["text"]))
            elif b is not None and not isinstance(b, dict):
                parts.append(str(b))
        return "\n".join(parts)
    return str(content)


def _to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Translate OpenAI-shaped turns to Anthropic message format.

    Plain ``{"role","content"}`` text turns pass through unchanged (so every
    non-tool caller is unaffected). Tool turns are translated so multi-turn tool
    conversations work: an assistant turn carrying ``tool_calls`` becomes an
    assistant message with ``tool_use`` blocks, and ``role:"tool"`` results are
    gathered into a following user message of ``tool_result`` blocks (Anthropic
    puts tool results in a user turn, and several in one turn).
    """
    out: list[dict[str, Any]] = []
    pending_results: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal pending_results
        if pending_results:
            out.append({"role": "user", "content": pending_results})
            pending_results = []

    for m in messages:
        role = m.get("role")
        if role == "tool":
            pending_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": m.get("tool_call_id", ""),
                    "content": _text_of_content(m.get("content")),
                }
            )
            continue
        flush()
        if role == "assistant" and m.get("tool_calls"):
            blocks: list[dict[str, Any]] = []
            text = _text_of_content(m.get("content"))
            if text:
                blocks.append({"type": "text", "text": text})
            for tc in m["tool_calls"]:
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                args = fn.get("arguments", "{}")
                try:
                    inp = json.loads(args) if isinstance(args, str) else (args or {})
                except json.JSONDecodeError:
                    inp = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.get("id", ""),
                        "name": fn.get("name", ""),
                        "input": inp,
                    }
                )
            out.append({"role": "assistant", "content": blocks})
        else:
            # Plain turn: pass content through as-is (string, or already-blocks).
            out.append({"role": role, "content": m.get("content")})
    flush()
    return out


def _anthropic_tool_calls(content: Any) -> list[dict[str, Any]]:
    """Extract Anthropic ``tool_use`` blocks as OpenAI-shape ``tool_calls``."""
    calls: list[dict[str, Any]] = []
    for b in content or []:
        if getattr(b, "type", None) != "tool_use":
            continue
        calls.append(
            {
                "id": getattr(b, "id", ""),
                "type": "function",
                "function": {
                    "name": getattr(b, "name", ""),
                    "arguments": json.dumps(getattr(b, "input", {}) or {}),
                },
            }
        )
    return calls


class AnthropicProvider:
    def __init__(
        self,
        *,
        max_tokens: int = 512,
        effort: str = "low",
        thinking: bool = False,
        timeout: float = 120.0,
        max_retries: int = 4,
        client: Any = None,
    ) -> None:
        """Create a live Anthropic provider.

        Parameters
        ----------
        max_tokens: per-call output cap (kept modest to bound cost/variance).
        effort: output_config effort ("low" by default for cheap measurement).
        thinking: if False, send thinking disabled (allowed on Haiku 5.5 at
            effort <= high) to cut output-token cost and variance; if True, use
            adaptive thinking.
        timeout: per-request timeout in seconds. A stuck/dropped connection
            aborts after this instead of hanging forever (the SDK default is
            600s, which lets a stall block a batch run for ten minutes a call).
        max_retries: SDK automatic retries (exponential backoff) on timeout /
            connection / 429 / 5xx. With a short ``timeout`` this turns a transient
            network stall into a brief pause rather than a dead run.
        client: inject a pre-built SDK client (tests); otherwise one is created,
            which requires the ``anthropic`` package and credentials.
        """
        self.max_tokens = max_tokens
        self.effort = effort
        self.thinking = thinking
        self.timeout = timeout
        self.max_retries = max_retries
        if client is not None:
            self._client = client
        else:
            import anthropic  # lazy: only needed for a live provider

            self._client = anthropic.Anthropic(timeout=timeout, max_retries=max_retries)

    def _thinking_payload(self, model: str) -> dict[str, str]:
        """Thinking config for this model.

        ``thinking=True`` -> adaptive. ``thinking=False`` means "don't think
        before responding", but the wire token differs by model: Haiku 5.5 takes
        ``{"type": "disabled"}``, while Sonnet/Opus 5.5 reject that and require
        ``{"type": "between_tools"}`` (they emit between-tool updates as thinking
        blocks, so that is their no-pre-thinking mode). With no tools in play it
        is effectively off either way.
        """
        if self.thinking:
            return {"type": "adaptive"}
        if model.startswith("claude-haiku"):
            return {"type": "disabled"}
        return {"type": "between_tools"}

    def complete(
        self,
        *,
        model: str,
        system: str | None,
        messages: list[Message],
        cache: bool = False,
        stop_sequences: list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        if response_format is not None and response_format.get("type") != "text":
            raise UnsupportedRequest(
                f"response_format {response_format.get('type')!r} is not supported "
                "for Anthropic models"
            )
        # Current Claude models reject non-default sampling settings with a 400,
        # so temperature is not sent; the response says it was ignored.
        ignored = ["temperature"] if temperature not in (None, 1, 1.0) else []
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens or self.max_tokens,
            # Translate OpenAI-shaped turns (incl. tool_calls / tool results) to
            # Anthropic blocks; plain text turns pass through unchanged.
            "messages": _to_anthropic_messages(messages),
            "output_config": {"effort": self.effort},
        }
        if system is not None:
            kwargs["system"] = system
        if cache:
            # Auto-cache the last cacheable block (the growing prefix).
            kwargs["cache_control"] = {"type": "ephemeral"}
        if stop_sequences:
            # Drop empties; the API accepts at most 4 stop sequences.
            seqs = [s for s in stop_sequences if s][:4]
            if seqs:
                kwargs["stop_sequences"] = seqs
        if tools:
            anth_tools = _openai_tools_to_anthropic(tools)
            if anth_tools:
                kwargs["tools"] = anth_tools
                choice = _openai_tool_choice_to_anthropic(tool_choice)
                if choice is not None:
                    kwargs["tool_choice"] = choice
        kwargs["thinking"] = self._thinking_payload(model)

        resp = self._client.messages.create(**kwargs)

        text = "".join(
            b.text for b in resp.content if getattr(b, "type", None) == "text"
        )
        tool_calls = _anthropic_tool_calls(resp.content)
        u = resp.usage
        usage = Usage(
            input_tokens=getattr(u, "input_tokens", 0) or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
            output_tokens=getattr(u, "output_tokens", 0) or 0,
        )
        stop_reason = getattr(resp, "stop_reason", None)
        finish_reason = "tool_calls" if tool_calls else _finish_reason(stop_reason)
        return LLMResponse(
            text=text, model=model, usage=usage, raw=resp,
            tool_calls=tool_calls or None, finish_reason=finish_reason,
            ignored_params=ignored or None,
        )
