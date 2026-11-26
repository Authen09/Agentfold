"""G0 per-key budget store: in-memory spend tracking + cap check."""

from __future__ import annotations

from agentfold.gateway.budget_store import InMemoryBudgetStore


def test_add_and_spent() -> None:
    store = InMemoryBudgetStore()
    assert store.spent("k") == 0.0
    store.add("k", 0.01)
    store.add("k", 0.02)
    assert abs(store.spent("k") - 0.03) < 1e-12
    assert store.spent("other") == 0.0


def test_remaining_and_exhausted_with_cap() -> None:
    store = InMemoryBudgetStore()
    store.add("k", 0.40)
    assert abs(store.remaining("k", 0.50) - 0.10) < 1e-12
    assert store.exhausted("k", 0.50) is False
    store.add("k", 0.20)  # now 0.60 > 0.50
    assert store.remaining("k", 0.50) == 0.0
    assert store.exhausted("k", 0.50) is True


def test_no_cap_never_exhausted() -> None:
    store = InMemoryBudgetStore()
    store.add("k", 1000.0)
    assert store.exhausted("k", None) is False
    assert store.remaining("k", None) == float("inf")


def test_reset() -> None:
    store = InMemoryBudgetStore()
    store.add("k", 5.0)
    store.reset("k")
    assert store.spent("k") == 0.0
