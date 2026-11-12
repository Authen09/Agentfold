"""FakeLLM — a deterministic, offline provider for tests and dry runs.

It never makes a network call. Crucially, it *simulates Anthropic prompt
caching* so the measurement harness can be exercised end-to-end without spending
money: when ``cache=True`` and the stable prefix (system + messages[:-1]) has
been seen before, it reports ``cache_read_tokens`` for that prefix instead of
full ``input_tokens`` — exactly the behavior a single growing cached
conversation produces, and the behavior separate per-agent calls mostly do NOT
(their prefixes differ), which is what Phase 1 measures.

Token counts use a simple chars/4 heuristic; this is an estimator, not a real
tokenizer, and is only meaningful in FakeLLM-based tests.
"""

from __future__ import annotations

import hashlib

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
        self._seen_prefixes: set[str] = set()
        self.calls: int = 0

    def reset_cache(self) -> None:
        """Forget cached prefixes (e.g. to simulate a cold cache / new run)."""
        self._seen_prefixes.clear()

    def complete(
        self,
        *,
        model: str,
        system: str | None,
        messages: list[Message],
        cache: bool = False,
    ) -> LLMResponse:
        self.calls += 1
        if not messages:
            raise ValueError("messages must be non-empty")

        prefix = _prefix_text(system, messages)
        last = str(messages[-1].get("content", ""))
        prefix_toks = approx_tokens(prefix)
        last_toks = approx_tokens(last)

        usage = Usage(output_tokens=self._output_tokens)

        if cache and prefix_toks > 0:
            key = hashlib.sha256(f"{model}\x00{prefix}".encode()).hexdigest()
            if key in self._seen_prefixes:
                usage.cache_read_tokens = prefix_toks
                usage.input_tokens = last_toks
            else:
                self._seen_prefixes.add(key)
                usage.cache_write_tokens = prefix_toks
                usage.input_tokens = last_toks
        else:
            usage.input_tokens = prefix_toks + last_toks

        # Deterministic, content-free text (never echo prompt content verbatim).
        digest = hashlib.sha256(last.encode()).hexdigest()[:8]
        text = f"[fake:{model}:{digest}]"
        return LLMResponse(text=text, model=model, usage=usage, latency_s=0.0)
