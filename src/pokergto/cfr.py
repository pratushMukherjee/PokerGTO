"""Vanilla Counterfactual Regret Minimization (CFR).

Generic framework: the game-specific module (kuhn.py / leduc.py) defines the
game tree traversal; this module provides the `InfoSetNode` bookkeeping and the
regret-matching / strategy-averaging primitives.
"""

from __future__ import annotations

import numpy as np


class InfoSetNode:
    """Per-information-set storage for regrets and cumulative strategy.

    Attributes
    ----------
    num_actions : int
    cumulative_regret : np.ndarray, shape (num_actions,)
        R[a] in standard CFR notation.
    cumulative_strategy : np.ndarray, shape (num_actions,)
        S[a] -- sum over iterations of (reach_prob * current_strategy[a]).
    """

    __slots__ = ("num_actions", "cumulative_regret", "cumulative_strategy")

    def __init__(self, num_actions: int) -> None:
        self.num_actions = num_actions
        self.cumulative_regret = np.zeros(num_actions, dtype=np.float64)
        self.cumulative_strategy = np.zeros(num_actions, dtype=np.float64)

    def current_strategy(self) -> np.ndarray:
        """Regret-matching: sigma(a) = max(R[a], 0) / sum max(R[a'], 0)."""
        positive = np.maximum(self.cumulative_regret, 0.0)
        total = positive.sum()
        if total > 0.0:
            return positive / total
        return np.full(self.num_actions, 1.0 / self.num_actions, dtype=np.float64)

    def average_strategy(self) -> np.ndarray:
        """Normalised cumulative strategy; this is the quantity that
        converges to Nash in self-play."""
        total = self.cumulative_strategy.sum()
        if total > 0.0:
            return self.cumulative_strategy / total
        return np.full(self.num_actions, 1.0 / self.num_actions, dtype=np.float64)

    def update_regret(self, action_utilities: np.ndarray, node_utility: float,
                      counterfactual_reach: float) -> None:
        """Standard CFR regret update: R[a] += pi_{-i} * (u(a) - u_node)."""
        self.cumulative_regret += counterfactual_reach * (action_utilities - node_utility)

    def update_strategy(self, strategy: np.ndarray, own_reach: float) -> None:
        """Accumulate current strategy weighted by player's own reach."""
        self.cumulative_strategy += own_reach * strategy


def regret_matching(cumulative_regret: np.ndarray) -> np.ndarray:
    """Stateless version of InfoSetNode.current_strategy for testing."""
    positive = np.maximum(cumulative_regret, 0.0)
    total = positive.sum()
    if total > 0.0:
        return positive / total
    n = cumulative_regret.shape[0]
    return np.full(n, 1.0 / n, dtype=np.float64)


def normalize_strategy(strategy: np.ndarray) -> np.ndarray:
    """Ensure strategy is a proper probability distribution."""
    total = strategy.sum()
    if total > 0.0:
        return strategy / total
    n = strategy.shape[0]
    return np.full(n, 1.0 / n, dtype=np.float64)
