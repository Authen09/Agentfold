"""Per-key spend tracking for the gateway.

The gateway routes per *call*, not per task, so the per-query budget cap used by
``BudgetedClient`` is the wrong granularity for a tenant. This tracks cumulative
spend per API key against a cap that applies per calendar month (UTC). ``BudgetedClient`` still
meters and logs every individual call and enforces the global ``AGENTFOLD_MAX_USD`` safety
backstop; this layer is the per-tenant accounting on top.

G0 ships an in-memory store (fine for a single dev process). A ``BudgetStore``
Protocol is defined so a SQLite/Redis store that survives restarts and spans
processes can drop in later (design §4, G4) without touching the app.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

Clock = Callable[[], datetime]


def _utc_now() -> datetime:
    return datetime.now(UTC)


class BudgetStore(Protocol):
    """Per-key spend accounting for the current calendar month."""

    def spent(self, key: str) -> float: ...

    def add(self, key: str, usd: float) -> None: ...

    def remaining(self, key: str, cap: float | None) -> float: ...

    def exhausted(self, key: str, cap: float | None) -> bool: ...

    def reset(self, key: str) -> None: ...


class InMemoryBudgetStore:
    """Dict-backed spend tracker. Spend is lost on restart (G0 dev default)."""

    def __init__(self, *, clock: Clock = _utc_now) -> None:
        self._spent: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()
        self._clock = clock

    def _slot(self, key: str) -> tuple[str, str]:
        return key, self._clock().strftime("%Y-%m")

    def spent(self, key: str) -> float:
        return self._spent.get(self._slot(key), 0.0)

    def add(self, key: str, usd: float) -> None:
        # Read-modify-write under a lock: the app serves requests from a thread
        # pool, so an unlocked ``+=`` would lose concurrent updates to one key.
        with self._lock:
            slot = self._slot(key)
            self._spent[slot] = self._spent.get(slot, 0.0) + usd

    def remaining(self, key: str, cap: float | None) -> float:
        if cap is None:
            return float("inf")
        return max(0.0, cap - self.spent(key))

    def exhausted(self, key: str, cap: float | None) -> bool:
        if cap is None:
            return False
        return self.spent(key) >= cap

    def reset(self, key: str) -> None:
        with self._lock:
            self._spent.pop(self._slot(key), None)


class SqliteBudgetStore:
    """Per-key spend persisted to SQLite, so caps survive restarts and are shared
    across processes/workers pointing at the same file. Same contract as the
    in-memory store. A single connection (check_same_thread=False) guarded by a
    lock keeps the thread-pool's writes serialized and consistent."""

    def __init__(self, path: str | Path, *, clock: Clock = _utc_now) -> None:
        self._clock = clock
        self._path = str(path)
        parent = Path(self._path).parent
        if str(parent):
            parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS spend_monthly "
                "(key TEXT, period TEXT, usd REAL NOT NULL, PRIMARY KEY (key, period))"
            )
            self._migrate_lifetime_table()

    def _period(self) -> str:
        return self._clock().strftime("%Y-%m")

    def _migrate_lifetime_table(self) -> None:
        """Older versions kept one lifetime total per key. It can't be split by
        month, so count it toward the current month (errs toward the cap)."""
        old = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'spend'"
        ).fetchone()
        if not old:
            return
        self._conn.execute(
            "INSERT INTO spend_monthly(key, period, usd) SELECT key, ?, usd FROM spend",
            (self._period(),),
        )
        self._conn.execute("DROP TABLE spend")

    def spent(self, key: str) -> float:
        with self._lock:
            row = self._conn.execute(
                "SELECT usd FROM spend_monthly WHERE key = ? AND period = ?",
                (key, self._period()),
            ).fetchone()
        return float(row[0]) if row else 0.0

    def add(self, key: str, usd: float) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO spend_monthly(key, period, usd) VALUES(?, ?, ?) "
                "ON CONFLICT(key, period) DO UPDATE SET usd = usd + excluded.usd",
                (key, self._period(), usd),
            )
            self._conn.commit()

    def remaining(self, key: str, cap: float | None) -> float:
        if cap is None:
            return float("inf")
        return max(0.0, cap - self.spent(key))

    def exhausted(self, key: str, cap: float | None) -> bool:
        if cap is None:
            return False
        return self.spent(key) >= cap

    def reset(self, key: str) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM spend_monthly WHERE key = ? AND period = ?", (key, self._period())
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
