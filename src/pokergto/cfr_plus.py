"""CFR+ (Tammelin et al., 2015).

Two modifications vs. vanilla CFR:
  1. Regret floor: after each update, R[a] <- max(R[a], 0).
  2. Linear averaging: cumulative strategy is weighted by iteration t
     (so later, better strategies dominate).
"""

from __future__ import annotations

import numpy as np


class InfoSetNodePlus:
    """Information set for CFR+.

    Same public interface as InfoSetNode but with non-negative regret pruning
    and linear averaging weight.
    """

    __slots__ = ("num_actions", "cumulative_regret", "cumulative_strategy")

    def __init__(self, num_actions: int) -> None:
        self.num_actions = num_actions
        self.cumulative_regret = np.zeros(num_actions, dtype=np.float64)
        self.cumulative_strategy = np.zeros(num_actions, dtype=np.float64)

    def current_strategy(self) -> np.ndarray:
        positive = self.cumulative_regret  # already non-negative in CFR+
        total = positive.sum()
        if total > 0.0:
            return positive / total
        return np.full(self.num_actions, 1.0 / self.num_actions, dtype=np.float64)

    def average_strategy(self) -> np.ndarray:
        total = self.cumulative_strategy.sum()
        if total > 0.0:
            return self.cumulative_strategy / total
        return np.full(self.num_actions, 1.0 / self.num_actions, dtype=np.float64)

    def update_regret(self, action_utilities: np.ndarray, node_utility: float,
                      counterfactual_reach: float) -> None:
        self.cumulative_regret += counterfactual_reach * (action_utilities - node_utility)
        # CFR+ non-negative pruning
        np.maximum(self.cumulative_regret, 0.0, out=self.cumulative_regret)

    def update_strategy(self, strategy: np.ndarray, own_reach: float,
                        iteration: int) -> None:
        # Linear averaging: weight by iteration number t (1-indexed).
        self.cumulative_strategy += iteration * own_reach * strategy
