"""Core LLM data types shared by the client, providers, and harness.

Kept as plain dataclasses (PROJECT.md hard rule #8: prefer dataclasses over
frameworks). Messages are plain JSON-serializable dicts so runs can be logged
and replayed without custom encoders.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

# A chat message is a minimal JSON-serializable dict: {"role", "content"}.
Message = dict[str, Any]


class BudgetExceeded(RuntimeError):
    """Raised by the budgeted client when a run would exceed AGENTFOLD_MAX_USD.

    Carries the spend state so callers/tests can assert on it.
    """

    def __init__(self, spent_usd: float, max_usd: float, detail: str = "") -> None:
        self.spent_usd = spent_usd
        self.max_usd = max_usd
        msg = f"budget exceeded: spent ${spent_usd:.4f} of ${max_usd:.2f} cap"
        if detail:
            msg += f" ({detail})"
        super().__init__(msg)


class UnsupportedRequest(ValueError):
    """The request asks for something the chosen provider cannot honor."""

    status_code = 400


@dataclass
class Usage:
    """Token accounting for a single LLM call.

    Mirrors Anthropic's usage fields:
      - input_tokens: uncached input tokens (full price)
      - cache_read_tokens: tokens served from cache (~0.1x / ~0.05x price)
      - cache_write_tokens: tokens written to cache (~1.25x price)
      - output_tokens: generated tokens (output price)
    """

    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_input(self) -> int:
        """All input tokens regardless of cache state."""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )

    def as_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "output_tokens": self.output_tokens,
        }


@dataclass
class LLMResponse:
    """The result of one LLM call: text, token usage, model, and latency.

    ``tool_calls``/``finish_reason`` are populated only when the request carried
    tools and the model chose to call one (the gateway's tool-passthrough path).
    They default to ``None``/``None`` so every existing text-only caller is
    unchanged.
    """

    text: str
    model: str
    usage: Usage
    latency_s: float = 0.0
    raw: Any = field(default=None, repr=False)
    tool_calls: list[dict[str, Any]] | None = None
    finish_reason: str | None = None
    # Request settings the provider could not apply (e.g. "temperature").
    ignored_params: list[str] | None = None


class Provider(Protocol):
    """A provider turns (model, system, messages, cache) into an LLMResponse.

    ``cache=True`` requests a cache breakpoint over the stable prefix
    (system + messages[:-1]); providers that cannot cache ignore it.
    """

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
    ) -> LLMResponse: ...
