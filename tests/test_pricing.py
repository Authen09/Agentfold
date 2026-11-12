"""Price-table and cost-computation tests."""

from __future__ import annotations

import pytest

from agentfold.llm.pricing import PRICES, cost_breakdown, cost_usd
from agentfold.llm.types import Usage


def test_cost_uncached_haiku() -> None:
    # 1M input + 1M output on haiku = $0.10 + $0.50 = $0.60
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost_usd("claude-haiku-5-5", usage) == pytest.approx(0.60)


def test_cost_cached_is_cheaper_than_uncached() -> None:
    model = "claude-haiku-5-5"
    uncached = Usage(input_tokens=100_000, output_tokens=1_000)
    cached = Usage(input_tokens=0, cache_read_tokens=100_000, output_tokens=1_000)
    assert cost_usd(model, cached) < cost_usd(model, uncached)


def test_cache_read_rate_matches_table() -> None:
    model = "claude-haiku-5-5"
    usage = Usage(cache_read_tokens=1_000_000)
    assert cost_usd(model, usage) == pytest.approx(PRICES[model].cache_read)


def test_unknown_model_raises() -> None:
    with pytest.raises(KeyError):
        cost_usd("not-a-model", Usage(input_tokens=10))


def test_cost_breakdown_sums_to_total() -> None:
    usage = Usage(
        input_tokens=5000, cache_read_tokens=9000, cache_write_tokens=200, output_tokens=1500
    )
    i, o = cost_breakdown("claude-haiku-5-5", usage)
    assert i + o == pytest.approx(cost_usd("claude-haiku-5-5", usage))
    # output cost is output tokens only
    assert o == pytest.approx(1500 * PRICES["claude-haiku-5-5"].output / 1_000_000)
