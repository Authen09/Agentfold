"""FakeLLM — a deterministic, offline provider for tests and dry runs.

It never makes a network call. Crucially, it *simulates Anthropic PREFIX-based
prompt caching* so the measurement harness can be exercised end-to-end without
spending money. A cache hit is the number of tokens of the *longest previously
cached prefix that the current request's prefix starts with* — exactly how a
single growing cached conversation accumulates cache reads step after step, and
exactly why separate per-agent calls (whose prefixes diverge once each agent's
role prompt differs) get few or no reads. That difference is what Phase 1
measures.

This is an approximation for pipeline testing only: it is conservative about the
baseline (it won't credit sub-prefix reuse that real Anthropic might give across
agents sharing a system prefix), and token counts use a chars/4 heuristic, not a
real tokenizer. The LIVE run is the real measurement.
"""

from __future__ import annotations

import hashlib
from typing import Any

from .types import LLMResponse, Message, Usage


def approx_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token, min 1 for non-empty text."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def _prefix_text(system: str | None, messages: list[Message]) -> str:
    parts: list[str] = []
    if system:
        parts.append(system)
    for m in messages[:-1]:
        parts.append(str(m.get("content", "")))
    return "\n".join(parts)


class FakeLLM:
    """Deterministic provider with simulated prompt caching.

    Parameters
    ----------
    output_tokens:
        Fixed number of output tokens to report per call (keeps cost
        deterministic in tests).
    """

    def __init__(self, output_tokens: int = 40) -> None:
        self._output_tokens = output_tokens
        self._cached_prefixes: list[str] = []
        self.calls: int = 0

    def reset_cache(self) -> None:
        """Forget cached prefixes (e.g. to simulate a cold cache / new run)."""
        self._cached_prefixes.clear()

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
        self.calls += 1
        if not messages:
            raise ValueError("messages must be non-empty")

        prefix = _prefix_text(system, messages)
        last = str(messages[-1].get("content", ""))
        last_toks = approx_tokens(last)

        usage = Usage(output_tokens=self._output_tokens)

        if cache and prefix:
            # Longest previously-cached prefix that `prefix` starts with.
            best_len = 0
            for s in self._cached_prefixes:
                if len(s) > best_len and prefix.startswith(s):
                    best_len = len(s)
            total_toks = approx_tokens(prefix)
            read_toks = approx_tokens(prefix[:best_len])
            usage.cache_read_tokens = read_toks
            usage.cache_write_tokens = max(0, total_toks - read_toks)
            usage.input_tokens = last_toks
            self._cached_prefixes.append(prefix)
        else:
            usage.input_tokens = approx_tokens(prefix) + last_toks

        # Deterministic, content-free text (never echo prompt content verbatim).
        digest = hashlib.sha256(last.encode()).hexdigest()[:8]

        # Tool passthrough: when the request carries tools, deterministically
        # "call" the first one with empty args, mirroring how a real model would
        # emit tool_calls. This lets the gateway's tool path be tested offline.
        if tools:
            first = tools[0]
            fn = first.get("function", first) if isinstance(first, dict) else {}
            name = str(fn.get("name", "tool")) if isinstance(fn, dict) else "tool"
            # Honor an explicit tool_choice naming a specific function.
            if isinstance(tool_choice, dict):
                chosen = tool_choice.get("function", tool_choice)
                if isinstance(chosen, dict) and chosen.get("name"):
                    name = str(chosen["name"])
            tool_calls = [
                {
                    "id": f"call_{digest}",
                    "type": "function",
                    "function": {"name": name, "arguments": "{}"},
                }
            ]
            return LLMResponse(
                text="", model=model, usage=usage, latency_s=0.0,
                tool_calls=tool_calls, finish_reason="tool_calls",
            )

        text = f"[fake:{model}:{digest}]"
        return LLMResponse(
            text=text, model=model, usage=usage, latency_s=0.0, finish_reason="stop"
        )
