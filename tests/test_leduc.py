"""Leduc CFR+ convergence tests."""

from __future__ import annotations

import numpy as np
import pytest

from pokergto.best_response import leduc_exploitability
from pokergto.leduc import LeducTrainer


def test_leduc_strategy_is_distribution_at_each_info_set() -> None:
    rng = np.random.default_rng(0)
    trainer = LeducTrainer()
    trainer.train(iterations=200, rng=rng)
    strat = trainer.get_average_strategy_dict()
    for key, sigma in strat.items():
        total = sum(sigma.values())
        assert abs(total - 1.0) < 1e-9, (
            f"Info set {key}: probabilities sum to {total}")
        for a, p in sigma.items():
            assert 0.0 <= p <= 1.0, f"{key}/{a}: invalid prob {p}"


def test_leduc_exploitability_monotone_decreasing() -> None:
    """Exploitability should decrease (mostly monotonically) with more
    iterations. We check it at a handful of checkpoints."""
    rng = np.random.default_rng(0)
    trainer = LeducTrainer()
    checkpoints = [50, 100, 200, 400, 800]
    expls = []
    last_iter = 0
    for n in checkpoints:
        trainer.train(n - last_iter, rng=rng)
        last_iter = n
        expls.append(leduc_exploitability(trainer))

    # CFR+ is designed so that exploitability is (roughly) monotone-decreasing.
    # We allow small bumps but require the final expl to be less than the first
    # and each successive checkpoint to be no worse than +20% of prior.
    assert expls[-1] < expls[0], (
        f"Exploitability did not decrease: {expls}")
    # Each successive exploitability should not be dramatically worse than
    # the previous.
    for i in range(1, len(expls)):
        assert expls[i] <= expls[i - 1] * 1.2 + 1e-4, (
            f"Non-monotone jump at step {i}: {expls}")


def test_leduc_exploitability_nonnegative() -> None:
    """Exploitability = sum of BR values is always >= 0 in a zero-sum game."""
    rng = np.random.default_rng(0)
    trainer = LeducTrainer()
    trainer.train(iterations=100, rng=rng)
    expl = leduc_exploitability(trainer)
    assert expl >= -1e-9, f"Exploitability {expl} is negative"
