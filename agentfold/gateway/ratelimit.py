"""Per-key rate limiting (token bucket) for the gateway (G4).

Each key gets a bucket of ``rpm`` tokens that refills continuously at rpm/60 per
second (burst = rpm). ``allow`` consumes a token or returns False. Thread-safe;
``now`` is injectable so the refill behavior is tested deterministically. rpm <= 0
means unlimited.
"""

from __future__ import annotations

import threading
import time


class RateLimiter:
    def __init__(self) -> None:
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, last_ts)
        self._lock = threading.Lock()

    def allow(self, key: str, rpm: int, *, now: float | None = None) -> bool:
        if not rpm or rpm <= 0:
            return True  # unlimited
        t = time.monotonic() if now is None else now
        rate = rpm / 60.0
        cap = float(rpm)
        with self._lock:
            tokens, last = self._buckets.get(key, (cap, t))
            tokens = min(cap, tokens + max(0.0, t - last) * rate)
            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, t)
                return True
            self._buckets[key] = (tokens, t)
            return False
