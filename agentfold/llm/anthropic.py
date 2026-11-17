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

from typing import Any

from .types import LLMResponse, Message, Usage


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
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": self.max_tokens,
            "messages": messages,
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
        kwargs["thinking"] = self._thinking_payload(model)

        resp = self._client.messages.create(**kwargs)

        text = "".join(
            b.text for b in resp.content if getattr(b, "type", None) == "text"
        )
        u = resp.usage
        usage = Usage(
            input_tokens=getattr(u, "input_tokens", 0) or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
            output_tokens=getattr(u, "output_tokens", 0) or 0,
        )
        return LLMResponse(text=text, model=model, usage=usage, raw=resp)
