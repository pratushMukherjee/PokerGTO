"""Kuhn Poker: game tree + CFR trainer + CLI.

Deck = {J, Q, K} (encoded 0, 1, 2). Each player antes 1 and is dealt 1 private
card. Action alphabet: 'p' = pass/check/fold, 'b' = bet/call.

Terminal histories and payoffs (from P1's perspective; P1 acts first):
  pp       -> showdown, pot = 2, winner takes +1 / -1
  pbp      -> P1 folded after P2 bet, P2 wins P1's ante: P1 gets -1
  pbb      -> showdown, pot = 4, winner takes +2 / -2
  bp       -> P2 folded: P1 wins +1
  bb       -> showdown, pot = 4, winner takes +2 / -2

Known Nash family (parameterised by alpha in [0, 1/3]):
  P1 with J: bet with prob alpha          (bluff)
  P1 with Q: check always
  P1 with K: bet with prob 3*alpha        (balanced value-bet)
  P2 with J: after check -> bet with prob 1/3
             after bet   -> fold always
  P2 with Q: after check -> check always
             after bet   -> call with prob alpha + 1/3
  P2 with K: after check -> bet always
             after bet   -> call always

The game value to P1 is -1/18 under any equilibrium.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from pokergto.cfr import InfoSetNode


ACTIONS: Tuple[str, str] = ("p", "b")  # pass, bet
NUM_ACTIONS = 2
CARDS: Tuple[int, int, int] = (0, 1, 2)  # J, Q, K
CARD_NAMES = {0: "J", 1: "Q", 2: "K"}


def _is_terminal(history: str) -> bool:
    return history in {"pp", "pbp", "pbb", "bp", "bb"}


def _terminal_utility(history: str, cards: Tuple[int, int]) -> float:
    """Utility from the perspective of the player to act at the start
    (P1) -- but we will return utility for the *current* traverser later."""
    p1_card, p2_card = cards
    p1_wins_showdown = p1_card > p2_card
    if history == "pp":
        return 1.0 if p1_wins_showdown else -1.0
    if history == "pbp":
        return -1.0  # P1 folded
    if history == "pbb":
        return 2.0 if p1_wins_showdown else -2.0
    if history == "bp":
        return 1.0  # P2 folded
    if history == "bb":
        return 2.0 if p1_wins_showdown else -2.0
    raise ValueError(f"not terminal: {history}")


def _player_to_act(history: str) -> int:
    """Return 0 for P1, 1 for P2."""
    return len(history) % 2


def info_set_key(card: int, history: str) -> str:
    return f"{CARD_NAMES[card]}:{history}"


class KuhnTrainer:
    """Vanilla CFR solver for Kuhn Poker via full-tree recursion."""

    def __init__(self) -> None:
        self.nodes: Dict[str, InfoSetNode] = {}

    def _get_node(self, key: str) -> InfoSetNode:
        node = self.nodes.get(key)
        if node is None:
            node = InfoSetNode(NUM_ACTIONS)
            self.nodes[key] = node
        return node

    def _cfr(self, cards: Tuple[int, int], history: str,
             reach_p1: float, reach_p2: float) -> float:
        """Return expected utility for the player who is about to act's
        opponent... no, standard CFR convention: return utility to the
        player who is currently to act.

        We use the *traversing* convention: value returned is from the
        perspective of the player to act at this node.
        """
        if _is_terminal(history):
            # Convert P1-perspective terminal utility to the perspective of
            # the player who was about to act at this node.  Because the
            # node we call cfr on was a node where `_player_to_act(history)`
            # *would* have acted, but the history is already terminal; we
            # just need P1-perspective utility signed by whose turn it was
            # at the parent. Simpler: we always return P1-perspective at
            # terminals and flip signs on the way up explicitly.
            #
            # Implementation choice: return P1-perspective, and the caller
            # flips when needed.
            return _terminal_utility(history, cards)

        player = _player_to_act(history)
        card = cards[player]
        key = info_set_key(card, history)
        node = self._get_node(key)

        strategy = node.current_strategy()
        own_reach = reach_p1 if player == 0 else reach_p2
        node.update_strategy(strategy, own_reach)

        action_utilities_p1 = np.zeros(NUM_ACTIONS, dtype=np.float64)
        for a_idx, a in enumerate(ACTIONS):
            next_history = history + a
            if player == 0:
                action_utilities_p1[a_idx] = self._cfr(
                    cards, next_history,
                    reach_p1 * strategy[a_idx], reach_p2,
                )
            else:
                action_utilities_p1[a_idx] = self._cfr(
                    cards, next_history,
                    reach_p1, reach_p2 * strategy[a_idx],
                )

        # Utility from current player's perspective:
        sign = 1.0 if player == 0 else -1.0
        action_utilities = sign * action_utilities_p1
        node_utility = float(strategy @ action_utilities)
        cf_reach = reach_p2 if player == 0 else reach_p1
        node.update_regret(action_utilities, node_utility, cf_reach)

        # Return P1-perspective utility so the recursion is consistent.
        return float(strategy @ action_utilities_p1)

    def train(self, iterations: int, rng: np.random.Generator | None = None,
              verbose: bool = False) -> List[float]:
        """Run CFR for `iterations` iterations over all 6 card deals.

        Returns the list of running-average game values to P1 per iteration
        (useful for debugging; not exploitability).
        """
        if rng is None:
            rng = np.random.default_rng(0)
        deals = [(i, j) for i in CARDS for j in CARDS if i != j]

        util_sum = 0.0
        history_log: List[float] = []
        for t in range(1, iterations + 1):
            iter_util = 0.0
            for cards in deals:
                iter_util += self._cfr(cards, "", 1.0, 1.0)
            iter_util /= len(deals)
            util_sum += iter_util
            history_log.append(util_sum / t)
            if verbose and t % max(1, iterations // 10) == 0:
                print(f"iter {t:>6}: running avg P1 util = {util_sum / t:+.5f}")
        return history_log

    def get_average_strategy(self) -> Dict[str, np.ndarray]:
        return {k: v.average_strategy() for k, v in self.nodes.items()}

    def get_average_strategy_dict(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for k, v in self.nodes.items():
            avg = v.average_strategy()
            out[k] = {ACTIONS[i]: float(avg[i]) for i in range(NUM_ACTIONS)}
        return out


# --------------------------------------------------------------------------- #
#  Enumeration utilities for best-response / exploitability (used by tests)
# --------------------------------------------------------------------------- #

def all_info_sets() -> List[str]:
    """Every reachable information set in Kuhn Poker."""
    # P1 decision points: card + "" and card + "pb"
    # P2 decision points: card + "p" and card + "b"
    keys = []
    for c in CARDS:
        keys.append(info_set_key(c, ""))
        keys.append(info_set_key(c, "pb"))
        keys.append(info_set_key(c, "p"))
        keys.append(info_set_key(c, "b"))
    return keys


def all_deals() -> List[Tuple[int, int]]:
    return [(i, j) for i in CARDS for j in CARDS if i != j]


def _expected_value_under(
    cards: Tuple[int, int],
    history: str,
    strategy_p1: Dict[str, np.ndarray],
    strategy_p2: Dict[str, np.ndarray],
) -> float:
    """Expected utility to P1 under (strategy_p1, strategy_p2), full tree."""
    if _is_terminal(history):
        return _terminal_utility(history, cards)
    player = _player_to_act(history)
    card = cards[player]
    key = info_set_key(card, history)
    sigma = strategy_p1[key] if player == 0 else strategy_p2[key]
    total = 0.0
    for a_idx, a in enumerate(ACTIONS):
        total += sigma[a_idx] * _expected_value_under(
            cards, history + a, strategy_p1, strategy_p2,
        )
    return total


def expected_value(
    strategy_p1: Dict[str, np.ndarray],
    strategy_p2: Dict[str, np.ndarray],
) -> float:
    total = 0.0
    deals = all_deals()
    for cards in deals:
        total += _expected_value_under(cards, "", strategy_p1, strategy_p2)
    return total / len(deals)


# --------------------------------------------------------------------------- #
#  CLI entry point
# --------------------------------------------------------------------------- #

def _cli() -> None:
    parser = argparse.ArgumentParser(description="Train CFR on Kuhn Poker.")
    parser.add_argument("--iterations", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=str,
                        default="results/kuhn_strategy.json")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    trainer = KuhnTrainer()
    trainer.train(args.iterations, rng=rng, verbose=True)
    avg = trainer.get_average_strategy_dict()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(avg, indent=2, sort_keys=True))
    print(f"Saved strategy to {out_path}")
    for key in sorted(avg):
        sig = avg[key]
        print(f"  {key:10s}  p={sig['p']:.4f}  b={sig['b']:.4f}")


if __name__ == "__main__":
    _cli()
