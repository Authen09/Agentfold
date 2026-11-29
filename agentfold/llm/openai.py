"""OpenAI provider adapter (implements the ``Provider`` protocol).

Lets a route tier be a GPT model, so the gateway can route across providers
(e.g. Haiku cheap -> GPT full, or vice-versa). The ``openai`` SDK is imported
lazily inside ``__init__`` so this module imports and type-checks with no SDK or
key present; only constructing an ``OpenAIProvider`` needs them.

The gateway's internal message shape is already OpenAI-flavored (role
user/assistant/tool, assistant ``tool_calls``, tool ``tool_call_id``), so turns
mostly pass straight through — ``system`` is prepended as a system message and
``tools``/``tool_choice`` are already native. Caching is automatic on OpenAI's
side, so the ``cache`` flag is a no-op here.

The API key is read from the environment by the SDK (OPENAI_API_KEY); this
adapter never takes, stores, or logs a key.
"""

from __future__ import annotations

from typing import Any

from .types import LLMResponse, Message, Usage


class OpenAIProvider:
    def __init__(
        self,
        *,
        max_tokens: int = 512,
        timeout: float = 120.0,
        max_retries: int = 4,
        client: Any = None,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        if client is not None:
            self._client = client
        else:
            import openai  # lazy: only needed for a live provider

            # base_url/api_key let this adapter talk to ANY OpenAI-compatible
            # endpoint (Gemini's compat API, Ollama, Groq, OpenRouter, …), not
            # just api.openai.com. Omitted -> the SDK's defaults (OpenAI + env key).
            kwargs: dict[str, Any] = {"timeout": timeout, "max_retries": max_retries}
            if base_url:
                kwargs["base_url"] = base_url
            if api_key:
                kwargs["api_key"] = api_key
            self._client = openai.OpenAI(**kwargs)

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
        wire: list[dict[str, Any]] = []
        if system is not None:
            wire.append({"role": "system", "content": system})
        # Internal turns are already OpenAI-shaped; pass them through.
        wire.extend(dict(m) for m in messages)

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": wire,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if response_format is not None:
            kwargs["response_format"] = response_format
        if stop_sequences:
            seqs = [s for s in stop_sequences if s]
            if seqs:
                kwargs["stop"] = seqs
        if tools:
            kwargs["tools"] = tools
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice

        resp = self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        msg = choice.message
        text = getattr(msg, "content", None) or ""
        tool_calls = _openai_tool_calls(getattr(msg, "tool_calls", None))
        usage = _usage_of(getattr(resp, "usage", None))
        finish = getattr(choice, "finish_reason", None) or "stop"
        return LLMResponse(
            text=text, model=model, usage=usage, raw=resp,
            tool_calls=tool_calls or None, finish_reason=finish,
        )


def _openai_tool_calls(raw: Any) -> list[dict[str, Any]]:
    """Normalize SDK tool_call objects to plain OpenAI-shaped dicts."""
    calls: list[dict[str, Any]] = []
    for tc in raw or []:
        fn = getattr(tc, "function", None)
        calls.append(
            {
                "id": getattr(tc, "id", ""),
                "type": "function",
                "function": {
                    "name": getattr(fn, "name", "") if fn else "",
                    "arguments": getattr(fn, "arguments", "") if fn else "",
                },
            }
        )
    return calls


def _usage_of(u: Any) -> Usage:
    """Map OpenAI usage to agentfold's Usage (cached tokens -> cache_read)."""
    if u is None:
        return Usage()
    prompt = getattr(u, "prompt_tokens", 0) or 0
    completion = getattr(u, "completion_tokens", 0) or 0
    details = getattr(u, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) or 0 if details is not None else 0
    return Usage(
        input_tokens=max(0, prompt - cached),
        cache_read_tokens=cached,
        cache_write_tokens=0,  # OpenAI caches automatically; no explicit write class
        output_tokens=completion,
    )
