"""Solver converges into the known Kuhn Poker Nash family."""

from __future__ import annotations

import numpy as np
import pytest

from pokergto.best_response import kuhn_exploitability
from pokergto.kuhn import ACTIONS, KuhnTrainer, all_info_sets, info_set_key, NUM_ACTIONS


def _train(iterations: int = 100_000, seed: int = 0) -> KuhnTrainer:
    rng = np.random.default_rng(seed)
    trainer = KuhnTrainer()
    trainer.train(iterations, rng=rng)
    return trainer


def test_kuhn_converges_to_equilibrium_family() -> None:
    """After 100k CFR iters, the average strategy should satisfy the known
    Nash-family constraints (up to ~0.02 tolerance).

    Family parameterisation (alpha in [0, 1/3]):
      P1-J-"":  bet alpha                     P1-J-"pb": fold
      P1-Q-"":  check                         P1-Q-"pb": call alpha + 1/3
      P1-K-"":  bet 3*alpha                   P1-K-"pb": call
      P2-J-"p": bet 1/3                       P2-J-"b": fold
      P2-Q-"p": check                         P2-Q-"b": call 1/3
      P2-K-"p": bet                           P2-K-"b": call
    """
    tol = 0.02
    trainer = _train(iterations=100_000, seed=0)
    avg = trainer.get_average_strategy_dict()
    p = lambda k, a: avg[k][a]

    # Invariant parts of the family (not parameterised by alpha):
    assert p("Q:", "p") > 1 - tol, "P1 should always check with Q"
    assert abs(p("J:p", "b") - 1 / 3) < tol + 0.01, f"P2 J-bluff {p('J:p', 'b')}"
    assert p("J:b", "p") > 1 - tol, "P2 should fold J facing a bet"
    assert p("K:p", "b") > 1 - tol, "P2 should bet K after P1 checked"
    assert p("K:b", "b") > 1 - tol, "P2 should call K facing a bet"
    assert p("Q:p", "p") > 1 - tol, "P2 should check Q after P1 checked"
    assert abs(p("Q:b", "b") - 1 / 3) < tol + 0.01, f"P2 Q-call {p('Q:b', 'b')}"
    assert p("K:pb", "b") > 1 - tol, "P1 should call K after check-raise"
    assert p("J:pb", "p") > 1 - tol, "P1 should fold J after check-raise"

    # Parameterised parts: extract alpha and verify coupled constraints.
    alpha_from_J = p("J:", "b")
    alpha_from_K = p("K:", "b") / 3.0
    alpha_from_Q_pb = p("Q:pb", "b") - 1 / 3

    # Each alpha estimate must lie in [1/3 - tol, 1/3 + tol] -- the precise
    # family-member to which CFR converges is parameterised, but the three
    # estimates must all agree.
    assert 0 - tol <= alpha_from_J <= 1 / 3 + tol, (
        f"alpha from J = {alpha_from_J} outside [0, 1/3]")
    assert 0 - tol <= alpha_from_K <= 1 / 3 + tol, (
        f"alpha from K = {alpha_from_K} outside [0, 1/3]")
    assert 0 - tol <= alpha_from_Q_pb <= 1 / 3 + tol, (
        f"alpha from Q-pb = {alpha_from_Q_pb} outside [0, 1/3]")

    # The three alpha estimates must be consistent with each other.
    assert abs(alpha_from_J - alpha_from_K) < 2 * tol, (
        f"alpha mismatch: J={alpha_from_J}, K={alpha_from_K}")
    assert abs(alpha_from_J - alpha_from_Q_pb) < 2 * tol, (
        f"alpha mismatch: J={alpha_from_J}, Q-pb={alpha_from_Q_pb}")


def test_kuhn_exploitability_small_after_training() -> None:
    trainer = _train(iterations=100_000, seed=0)
    avg = trainer.get_average_strategy_dict()
    # Convert to np.array format
    avg_arr = {}
    for k in all_info_sets():
        if k in avg:
            avg_arr[k] = np.array([avg[k][a] for a in ACTIONS])
        else:
            avg_arr[k] = np.full(NUM_ACTIONS, 1.0 / NUM_ACTIONS)
    expl = kuhn_exploitability(avg_arr)
    assert expl < 0.02, f"Kuhn exploitability {expl} too large after 100k iters"


def test_kuhn_strategy_is_distribution() -> None:
    trainer = _train(iterations=5000, seed=1)
    avg = trainer.get_average_strategy_dict()
    for key, sigma in avg.items():
        total = sigma["p"] + sigma["b"]
        assert abs(total - 1.0) < 1e-9, f"{key}: sum = {total}"
        assert 0 <= sigma["p"] <= 1
        assert 0 <= sigma["b"] <= 1
