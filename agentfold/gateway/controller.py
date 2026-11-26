"""QualityController — the active-mode quality floor + auto-tighten (gateway Phase B).

Active mode serves the cheap tier when the verifier is confident, but the verifier
can drift. To keep quality from silently sliding, a key can set a minimum
agreement floor. The gateway samples a fraction of active requests, runs the full
counterfactual + agreement judge on them (see route_call ``monitor``), and feeds
the result here. When the rolling agreement drops below the floor, the controller
raises ``force_full_prob`` — the probability a request is sent straight to full —
so routing *tightens* automatically; when agreement recovers above the floor it
relaxes again. It never drops below the floor silently: the worst case converges
to always-full (full quality, no saving).

Stateful and thread-safe (the app serves requests from a thread pool). Pure of any
LLM/provider dependency, so the control logic is tested deterministically.
"""

from __future__ import annotations

import random
import threading
from collections import deque


class QualityController:
    def __init__(
        self,
        floor: float,
        *,
        window: int = 50,
        min_samples: int = 10,
        step: float = 0.1,
        margin: float = 0.05,
        rng: random.Random | None = None,
    ) -> None:
        if not 0.0 <= floor <= 1.0:
            raise ValueError("floor must be in [0, 1]")
        self.floor = floor
        self.min_samples = min_samples
        self.step = step
        self.margin = margin
        self._window: deque[bool] = deque(maxlen=window)
        self.force_full_prob = 0.0
        self._rng = rng or random.Random()
        self._lock = threading.Lock()

    def observe(self, agree: bool) -> None:
        """Record one sampled cheap-vs-full agreement and adjust the tighten knob.

        Below the floor -> tighten (raise force_full_prob); comfortably above
        (floor + margin) -> relax. Hysteresis via the margin avoids oscillation.
        """
        with self._lock:
            self._window.append(bool(agree))
            if len(self._window) < self.min_samples:
                return
            rate = sum(self._window) / len(self._window)
            if rate < self.floor:
                self.force_full_prob = min(1.0, self.force_full_prob + self.step)
            elif rate > self.floor + self.margin:
                self.force_full_prob = max(0.0, self.force_full_prob - self.step)

    def rate(self) -> float | None:
        """Current rolling agreement rate, or None until a sample exists."""
        with self._lock:
            if not self._window:
                return None
            return sum(self._window) / len(self._window)

    def should_force_full(self) -> bool:
        """Whether to send the next request straight to full (probabilistic tighten)."""
        with self._lock:
            p = self.force_full_prob
        return self._rng.random() < p
