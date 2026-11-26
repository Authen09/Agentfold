"""Per-key spend tracking for the gateway.

The gateway routes per *call*, not per task, so the per-query budget cap used by
``BudgetedClient`` is the wrong granularity for a tenant. This tracks cumulative
spend per API key against a (monthly) cap. ``BudgetedClient`` still meters and
logs every individual call and enforces the global ``AGENTFOLD_MAX_USD`` safety
backstop; this layer is the per-tenant accounting on top.

G0 ships an in-memory store (fine for a single dev process). A ``BudgetStore``
Protocol is defined so a SQLite/Redis store that survives restarts and spans
processes can drop in later (design §4, G4) without touching the app.
"""

from __future__ import annotations

import threading
from typing import Protocol


class BudgetStore(Protocol):
    """Cumulative per-key spend accounting."""

    def spent(self, key: str) -> float: ...

    def add(self, key: str, usd: float) -> None: ...

    def remaining(self, key: str, cap: float | None) -> float: ...

    def exhausted(self, key: str, cap: float | None) -> bool: ...

    def reset(self, key: str) -> None: ...


class InMemoryBudgetStore:
    """Dict-backed spend tracker. Spend is lost on restart (G0 dev default)."""

    def __init__(self) -> None:
        self._spent: dict[str, float] = {}
        self._lock = threading.Lock()

    def spent(self, key: str) -> float:
        return self._spent.get(key, 0.0)

    def add(self, key: str, usd: float) -> None:
        # Read-modify-write under a lock: the app serves requests from a thread
        # pool, so an unlocked ``+=`` would lose concurrent updates to one key.
        with self._lock:
            self._spent[key] = self._spent.get(key, 0.0) + usd

    def remaining(self, key: str, cap: float | None) -> float:
        if cap is None:
            return float("inf")
        return max(0.0, cap - self.spent(key))

    def exhausted(self, key: str, cap: float | None) -> bool:
        if cap is None:
            return False
        return self.spent(key) >= cap

    def reset(self, key: str) -> None:
        self._spent.pop(key, None)
