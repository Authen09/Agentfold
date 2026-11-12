"""Model price table and cost computation (USD).

Prices are USD per 1,000,000 tokens, sourced from the Claude API pricing table
(cached 2026-11-03). Cache-read and cache-write rates follow Anthropic's model:
cache read is the published discounted rate; cache write is 1.25x the input rate.

This table is configurable on purpose (PROJECT.md Phase 3 wants a "configurable
price table"). Update it rather than hard-coding costs elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass

from .types import Usage


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1M tokens for each token class."""

    input: float
    cache_read: float
    cache_write: float
    output: float


# USD per 1M tokens. cache_write = 1.25 * input (Anthropic standard).
PRICES: dict[str, ModelPrice] = {
    "claude-haiku-5-5": ModelPrice(input=0.10, cache_read=0.01, cache_write=0.125, output=0.50),
    "claude-sonnet-5-5": ModelPrice(input=2.00, cache_read=0.10, cache_write=2.50, output=10.00),
    "claude-opus-5-5": ModelPrice(input=4.00, cache_read=0.20, cache_write=5.00, output=20.00),
}

_PER_TOKEN = 1_000_000.0


def cost_breakdown(
    model: str, usage: Usage, prices: dict[str, ModelPrice] | None = None
) -> tuple[float, float]:
    """Return (input_cost_usd, output_cost_usd) for one call's usage.

    Splitting them lets the harness isolate the caching effect (input side) from
    output-token differences between modes, which are a confound. Raises KeyError
    for an unknown model rather than guessing a price.
    """
    table = prices if prices is not None else PRICES
    p = table[model]
    input_cost = (
        usage.input_tokens * p.input
        + usage.cache_read_tokens * p.cache_read
        + usage.cache_write_tokens * p.cache_write
    ) / _PER_TOKEN
    output_cost = usage.output_tokens * p.output / _PER_TOKEN
    return input_cost, output_cost


def cost_usd(model: str, usage: Usage, prices: dict[str, ModelPrice] | None = None) -> float:
    """Total USD cost of one call's usage (input + output)."""
    i, o = cost_breakdown(model, usage, prices)
    return i + o
