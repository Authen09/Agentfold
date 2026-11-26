"""Per-key token-bucket rate limiter (G4)."""

from __future__ import annotations

from agentfold.gateway.ratelimit import RateLimiter


def test_unlimited_when_rpm_zero() -> None:
    rl = RateLimiter()
    assert all(rl.allow("k", 0, now=0.0) for _ in range(100))


def test_burst_then_block() -> None:
    rl = RateLimiter()
    # rpm=3 -> burst of 3 at t=0, 4th blocked.
    assert [rl.allow("k", 3, now=0.0) for _ in range(4)] == [True, True, True, False]


def test_refills_over_time() -> None:
    rl = RateLimiter()
    for _ in range(3):
        rl.allow("k", 3, now=0.0)  # drain
    assert rl.allow("k", 3, now=0.0) is False
    # 60/3 = 20s per token; after 20s one token is back.
    assert rl.allow("k", 3, now=20.0) is True
    assert rl.allow("k", 3, now=20.0) is False


def test_keys_are_independent() -> None:
    rl = RateLimiter()
    assert rl.allow("a", 1, now=0.0) is True
    assert rl.allow("a", 1, now=0.0) is False
    assert rl.allow("b", 1, now=0.0) is True  # separate bucket
