"""Best-response value must be >= average-strategy value for any strategy pair."""

from __future__ import annotations

import numpy as np
import pytest

from pokergto import kuhn
from pokergto.best_response import (
    _kuhn_br_value,
    kuhn_exploitability,
    leduc_exploitability,
)
from pokergto.kuhn import (
    ACTIONS,
    NUM_ACTIONS,
    KuhnTrainer,
    all_info_sets,
    expected_value,
    info_set_key,
)
from pokergto.leduc import LeducTrainer


def _random_kuhn_strategy(rng: np.random.Generator) -> dict:
    strat = {}
    for k in all_info_sets():
        # Dirichlet sample over 2 actions
        p = rng.dirichlet(np.ones(NUM_ACTIONS))
        strat[k] = p
    return strat


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_kuhn_br_value_dominates_value(seed: int) -> None:
    """For any (strategy_p1, strategy_p2), value of BR vs. opponent >=
    value of strategy vs. opponent."""
    rng = np.random.default_rng(seed)
    strat_p1 = _random_kuhn_strategy(rng)
    strat_p2 = _random_kuhn_strategy(rng)

    v_p1 = expected_value(strat_p1, strat_p2)  # P1's actual value
    br_p1 = _kuhn_br_value(0, strat_p2)
    # P1's actual utility cannot exceed BR utility against strat_p2
    assert br_p1 + 1e-9 >= v_p1, (
        f"BR_p1={br_p1} < v_p1={v_p1}")

    v_p2_as_p2 = -v_p1
    br_p2 = _kuhn_br_value(1, strat_p1)
    assert br_p2 + 1e-9 >= v_p2_as_p2


def test_kuhn_exploitability_zero_at_known_equilibrium() -> None:
    """Plug in a known Nash-family strategy (alpha = 1/3) and check
    exploitability is ~0."""
    alpha = 1.0 / 3.0
    # P1 strategy: bet J w/ prob alpha, check Q, bet K w/ prob 3*alpha = 1.
    # P1's second-round info sets (card + 'pb') -- Nash family:
    # With J: must fold (P2 has bet after P1 checked); with Q: call w/ prob
    # 1/3; with K: call always? Standard equilibrium: P1 after checking and
    # being raised -- with K calls always, with Q calls with prob 1/3, with
    # J folds.
    # P1 acts at "" (open) and "pb" (after P1 checked and P2 bet).
    # P2 acts at "p" (after P1 checked) and "b" (after P1 bet).
    # Nash family (alpha in [0, 1/3]):
    #   P1-J-"":  bet alpha                     P1-J-"pb": fold
    #   P1-Q-"":  check                          P1-Q-"pb": call alpha + 1/3
    #   P1-K-"":  bet 3*alpha                    P1-K-"pb": call
    #   P2-J-"p": bet 1/3                        P2-J-"b": fold
    #   P2-Q-"p": check                          P2-Q-"b": call 1/3
    #   P2-K-"p": bet                            P2-K-"b": call
    sig = {
        info_set_key(0, ""):   np.array([1 - alpha, alpha]),
        info_set_key(1, ""):   np.array([1.0, 0.0]),
        info_set_key(2, ""):   np.array([1 - 3 * alpha, 3 * alpha]),
        info_set_key(0, "pb"): np.array([1.0, 0.0]),
        info_set_key(1, "pb"): np.array([1 - (alpha + 1 / 3), alpha + 1 / 3]),
        info_set_key(2, "pb"): np.array([0.0, 1.0]),
        info_set_key(0, "p"):  np.array([2 / 3, 1 / 3]),
        info_set_key(1, "p"):  np.array([1.0, 0.0]),
        info_set_key(2, "p"):  np.array([0.0, 1.0]),
        info_set_key(0, "b"):  np.array([1.0, 0.0]),
        info_set_key(1, "b"):  np.array([2 / 3, 1 / 3]),
        info_set_key(2, "b"):  np.array([0.0, 1.0]),
    }
    expl = kuhn_exploitability(sig)
    assert expl < 1e-6, f"Exploitability at Nash = {expl}, expected ~ 0"


def test_leduc_exploitability_dominates_actual_value() -> None:
    """In Leduc, exploitability from BR is strictly non-negative."""
    rng = np.random.default_rng(0)
    trainer = LeducTrainer()
    trainer.train(iterations=50, rng=rng)
    expl = leduc_exploitability(trainer)
    assert expl >= -1e-9


def test_kuhn_br_improves_uniform_strategy() -> None:
    """Playing BR against a uniform opponent should give strictly positive
    value (uniform is not Nash)."""
    uniform = {
        k: np.full(NUM_ACTIONS, 0.5) for k in all_info_sets()
    }
    br_val_p1 = _kuhn_br_value(0, uniform)
    br_val_p2 = _kuhn_br_value(1, uniform)
    # Both players should be able to exploit uniform opponent.
    assert br_val_p1 > 0.0
    assert br_val_p2 > 0.0
