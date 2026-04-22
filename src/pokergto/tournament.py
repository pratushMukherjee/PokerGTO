"""Head-to-head simulator between two strategies over N hands.

Supports Kuhn Poker (one deck type). Each strategy is a
Dict[str, Dict[str, float]] mapping info-set key to action distribution.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from pokergto import kuhn
from pokergto import leduc


def _sample_action(
    sigma: Dict[str, float],
    rng: np.random.Generator,
    actions_order: Tuple[str, ...],
) -> str:
    probs = np.array([sigma.get(a, 0.0) for a in actions_order], dtype=np.float64)
    total = probs.sum()
    if total <= 0.0:
        probs[:] = 1.0 / len(actions_order)
    else:
        probs /= total
    idx = int(rng.choice(len(actions_order), p=probs))
    return actions_order[idx]


def play_kuhn_match(
    strategy_p1: Dict[str, Dict[str, float]],
    strategy_p2: Dict[str, Dict[str, float]],
    num_hands: int,
    rng: np.random.Generator,
) -> Tuple[float, List[float]]:
    """Play `num_hands` hands; alternate who acts first? In Kuhn the
    positions are fixed (P1 always acts first). Returns (mean_p1_util, per-hand list).
    """
    deals = kuhn.all_deals()
    results: List[float] = []
    total = 0.0
    for _ in range(num_hands):
        cards = deals[rng.integers(len(deals))]
        history = ""
        while not kuhn._is_terminal(history):
            player = kuhn._player_to_act(history)
            card = cards[player]
            key = kuhn.info_set_key(card, history)
            strat = strategy_p1 if player == 0 else strategy_p2
            action = _sample_action(strat[key], rng, kuhn.ACTIONS)
            history += action
        util = kuhn._terminal_utility(history, cards)
        results.append(util)
        total += util
    return total / num_hands, results


def play_leduc_match(
    strategy_p1: Dict[str, Dict[str, float]],
    strategy_p2: Dict[str, Dict[str, float]],
    num_hands: int,
    rng: np.random.Generator,
) -> Tuple[float, List[float]]:
    """Play `num_hands` hands of Leduc. Uniform draw from deck for hole cards
    and flop card."""
    deck = list(range(6))  # 0..5 representing (rank, copy)
    rank_of = [i // 2 for i in deck]  # 0,0,1,1,2,2
    results: List[float] = []
    total = 0.0
    for _ in range(num_hands):
        order = rng.permutation(6)
        p1_card_idx = order[0]
        p2_card_idx = order[1]
        flop_idx = order[2]
        hole = (rank_of[p1_card_idx], rank_of[p2_card_idx])

        # Preflop
        state = leduc.initial_state(hole)
        while not state.is_terminal():
            if state.is_chance():
                state = leduc.LeducState(
                    hole=state.hole, public=rank_of[flop_idx],
                    round_hist=state.round_hist,
                    round_idx=state.round_idx,
                    pot=state.pot,
                    num_raises=0,
                    to_act=0,
                    folded=None,
                )
                continue
            key = state.info_set_key()
            strat = strategy_p1 if state.to_act == 0 else strategy_p2
            actions = tuple(state.legal_actions())
            action_dict = strat.get(key)
            if action_dict is None:
                # unknown info-set: uniform over legal actions
                action = actions[rng.integers(len(actions))]
            else:
                action = _sample_action(action_dict, rng, actions)
                # Defensive: if sampled action is not legal, fall back.
                if action not in actions:
                    action = actions[rng.integers(len(actions))]
            state = state.apply(action)
        u1, u2 = state.terminal_utility()
        results.append(u1)
        total += u1
    return total / num_hands, results


def summarise(results: List[float]) -> Dict[str, float]:
    arr = np.array(results, dtype=np.float64)
    return {
        "n": float(len(arr)),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "sem": float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }
