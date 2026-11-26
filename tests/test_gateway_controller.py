"""QualityController: the active-mode quality floor + auto-tighten feedback loop."""

from __future__ import annotations

import random

from agentfold.gateway.controller import QualityController


def test_low_agreement_tightens_toward_full() -> None:
    c = QualityController(floor=0.9, min_samples=5, step=0.25)
    for _ in range(20):
        c.observe(False)  # way below floor
    assert c.force_full_prob == 1.0  # clamped up
    assert c.rate() == 0.0


def test_high_agreement_relaxes() -> None:
    c = QualityController(floor=0.5, min_samples=5, step=0.25, margin=0.05)
    # Start tightened, then feed strong agreement -> relax back down.
    for _ in range(10):
        c.observe(False)
    assert c.force_full_prob > 0.0
    for _ in range(50):
        c.observe(True)
    assert c.force_full_prob == 0.0


def test_no_change_before_min_samples() -> None:
    c = QualityController(floor=0.9, min_samples=10)
    for _ in range(9):
        c.observe(False)
    assert c.force_full_prob == 0.0  # not enough samples yet


def test_should_force_full_uses_prob() -> None:
    # force_full_prob driven to 1.0 -> should_force_full always True.
    c = QualityController(floor=1.0, min_samples=1, step=1.0, rng=random.Random(0))
    c.observe(False)
    assert c.force_full_prob == 1.0
    assert all(c.should_force_full() for _ in range(10))

    # prob 0 -> never force.
    c2 = QualityController(floor=0.0, min_samples=1, rng=random.Random(0))
    c2.observe(True)
    assert c2.force_full_prob == 0.0
    assert not any(c2.should_force_full() for _ in range(10))
