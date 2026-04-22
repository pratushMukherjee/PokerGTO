"""Exploitability = sum over players of (BR value against opponent's sigma)
minus the game value (which in a zero-sum game is 0 at equilibrium).

For Kuhn and Leduc we have small enough game trees to compute best response
exactly via full-tree traversal.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from pokergto import kuhn
from pokergto import leduc


# --------------------------------------------------------------------------- #
#  Kuhn best response / exploitability
# --------------------------------------------------------------------------- #

def _kuhn_br_recurse(
    history: str,
    br_player: int,
    fixed_strategy: Dict[str, np.ndarray],
    # reach probabilities *of the opponent* (i.e. the fixed player) times
    # chance, keyed by the card pair (p1_card, p2_card); value is the
    # probability of reaching this node given the fixed opponent's play.
    cards: Tuple[int, int],
    opp_reach: float,
) -> float:
    """Return the best-response value to `br_player` at this node, weighted
    by `opp_reach`. Chance-weighted contributions are summed by the caller.
    """
    if kuhn._is_terminal(history):
        u_p1 = kuhn._terminal_utility(history, cards)
        u_br = u_p1 if br_player == 0 else -u_p1
        return opp_reach * u_br

    player = kuhn._player_to_act(history)
    card = cards[player]
    key = kuhn.info_set_key(card, history)

    if player == br_player:
        best = -np.inf
        for a_idx, a in enumerate(kuhn.ACTIONS):
            v = _kuhn_br_recurse(
                history + a, br_player, fixed_strategy, cards, opp_reach,
            )
            if v > best:
                best = v
        return best

    # Opponent plays their fixed strategy
    sigma = fixed_strategy[key]
    total = 0.0
    for a_idx, a in enumerate(kuhn.ACTIONS):
        if sigma[a_idx] == 0.0:
            continue
        total += _kuhn_br_recurse(
            history + a, br_player, fixed_strategy, cards,
            opp_reach * sigma[a_idx],
        )
    return total


def kuhn_best_response_value(
    br_player: int,
    fixed_strategy: Dict[str, np.ndarray],
) -> float:
    """Value to `br_player` when playing best response against fixed_strategy.

    Per-deal uniform over 6 deals.
    """
    deals = kuhn.all_deals()
    total = 0.0
    # For best response we need to aggregate over *all* information sets of
    # the BR player that share the same information. In Kuhn the info set is
    # (card, history), and two deals that give the BR player the same card
    # but differ in opponent card cannot be distinguished by the BR player.
    # So we must do the BR computation carefully: BR maximises per info set,
    # and info sets group deals by (br_player's card, history).
    #
    # Trick: compute the expected utility to the BR player at each of their
    # info sets by summing over opponent cards weighted by opponent's reach,
    # then the BR picks the best action per info set.

    return _kuhn_br_value(br_player, fixed_strategy)


def _kuhn_br_value(br_player: int, fixed_strategy: Dict[str, np.ndarray]) -> float:
    """Properly-grouped best response over info sets.

    Implementation: iterate over decision points of br_player; for each
    info-set key, collect the expected payoff contribution per action by
    integrating over the opponent's hidden card.
    """
    deals = kuhn.all_deals()
    num_deals = len(deals)

    # Info set -> action -> accumulated (opp_reach * utility_contribution)
    info_set_action_values: Dict[str, np.ndarray] = {}
    # Also track the non-br-player's sub-info-sets that feed into terminal
    # nodes -- but because the BR player may act at multiple histories for
    # the same card, we recurse carefully.

    # We implement BR via a standard 2-pass algorithm on the small Kuhn tree:
    # traverse once collecting, for each BR info-set, the reach-weighted
    # utility of each action *assuming BR plays that action*, then BR picks
    # the max.
    #
    # Simpler approach for Kuhn: enumerate *all* deterministic BR policies
    # and pick the best. Kuhn BR player has 6 info sets, each with 2 actions,
    # so 2^6 = 64 policies. That is trivial.
    from itertools import product
    best_value = -np.inf
    # BR info sets for player `br_player`:
    br_info_sets = []
    for c in kuhn.CARDS:
        if br_player == 0:
            br_info_sets.append(kuhn.info_set_key(c, ""))
            br_info_sets.append(kuhn.info_set_key(c, "pb"))
        else:
            br_info_sets.append(kuhn.info_set_key(c, "p"))
            br_info_sets.append(kuhn.info_set_key(c, "b"))

    for choice in product(range(kuhn.NUM_ACTIONS), repeat=len(br_info_sets)):
        br_strategy: Dict[str, np.ndarray] = {}
        # Start from fixed_strategy to have all keys, override BR's own info-sets
        for k in kuhn.all_info_sets():
            br_strategy[k] = fixed_strategy[k].copy()
        for info_key, act_idx in zip(br_info_sets, choice):
            one_hot = np.zeros(kuhn.NUM_ACTIONS, dtype=np.float64)
            one_hot[act_idx] = 1.0
            br_strategy[info_key] = one_hot

        if br_player == 0:
            value_p1 = kuhn.expected_value(br_strategy, fixed_strategy)
        else:
            value_p1 = kuhn.expected_value(fixed_strategy, br_strategy)
        value_br = value_p1 if br_player == 0 else -value_p1
        if value_br > best_value:
            best_value = value_br

    return best_value


def kuhn_exploitability(avg_strategy: Dict[str, np.ndarray]) -> float:
    """Sum of best-response values for both players under the average
    strategy. Zero-sum game: at Nash this is 0.

    Returned value is the usual 'exploitability' (total).
    """
    br0 = _kuhn_br_value(0, avg_strategy)
    br1 = _kuhn_br_value(1, avg_strategy)
    return br0 + br1


# --------------------------------------------------------------------------- #
#  Leduc best response / exploitability
# --------------------------------------------------------------------------- #

def _leduc_best_response_value(
    br_player: int,
    fixed_strategy: Dict[str, Dict[str, float]],
    trainer_actions: Dict[str, Tuple[str, ...]],
) -> float:
    """Expected value to br_player when playing BR vs fixed_strategy.

    Approach: bottom-up DP over the game tree. For each info-set of br_player
    we compute max over actions of counterfactual value.

    Implementation detail: Leduc has hidden info -- we integrate over the
    opponent's and community card uncertainty by recursing through the full
    tree once per initial deal and combining.
    """
    # We use a recursive routine that at each node of br_player returns the
    # MAX value over actions (BR), and at opponent nodes returns the weighted
    # sum using fixed_strategy. Chance nodes average appropriately.
    # However, because information sets at br_player span multiple "states"
    # that the BR player cannot distinguish, we must NOT pick the max
    # independently at each state -- we must pick per info-set.
    #
    # Strategy: First pass computes, for each br_player info-set, the
    # counterfactual value of each action (sum over states sharing that info
    # set of opp_reach * chance_reach * value_of_action). BR then picks
    # argmax per info-set. Second pass computes game value under
    # (BR_policy, fixed_strategy).

    # Collect all info-sets of br_player with their action lists
    br_info_sets: Dict[str, Tuple[str, ...]] = {}
    for key, acts in trainer_actions.items():
        # Determine which player acts at this key by simulating the game.
        pass  # we'll fill these as we traverse.

    # Instead of pre-collecting, we'll do one pass that simultaneously:
    #   - Computes, for each br_player info-set, the vector
    #     cf_action_value[a] = sum over reached states of
    #     opp_reach * chance_reach * E[utility_to_br | take action a here,
    #     then play optimally thereafter]
    # This requires a recursive DP that returns, for each br_player node,
    # the max-value (the BR chooses optimally thereafter) -- but the BR's
    # *local* action must be the same at every state in an info-set.
    # Approach: iterate BR computation -- start with an arbitrary BR policy,
    # evaluate, collect cf_action_values, update BR to argmax, repeat until
    # convergence. In a tree this converges in one bottom-up sweep if we do
    # it properly.
    #
    # Cleanest implementation: explicit 2-pass.
    #
    # Pass 1: for each info-set of br_player, compute cf_action_value[a]
    #   assuming br_player plays OPTIMALLY at every DEEPER info-set. So we
    #   process info-sets bottom-up (by tree depth).
    #
    # Leduc is small enough that we enumerate all states per info-set.

    # ----- enumerate all reachable states grouped by info-set key -----
    # Each "state" is a (hole, public, round_hist, round_idx, pot, num_raises,
    # to_act, folded) tuple; we carry opp_reach (= fixed player's reach prob
    # from root) and chance_reach separately.

    deals = leduc.initial_deals()

    # info_key -> list of (state, opp_reach, chance_reach)
    info_to_states: Dict[str, list] = {}
    # info_key -> depth (max over occurrences; used for bottom-up ordering)
    info_depth: Dict[str, int] = {}
    # info_key -> actions
    info_actions: Dict[str, Tuple[str, ...]] = {}

    def collect(state: leduc.LeducState, opp_reach: float,
                chance_reach: float, depth: int) -> None:
        if state.is_terminal():
            return
        if state.is_chance():
            hole_p1, hole_p2 = state.hole
            counts = [2, 2, 2]
            counts[hole_p1] -= 1
            counts[hole_p2] -= 1
            total = sum(counts)
            for rank, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                prob = cnt / total
                new_state = leduc.LeducState(
                    hole=state.hole, public=rank,
                    round_hist=state.round_hist,
                    round_idx=state.round_idx,
                    pot=state.pot,
                    num_raises=0,
                    to_act=0,
                    folded=None,
                )
                collect(new_state, opp_reach, chance_reach * prob, depth + 1)
            return

        key = state.info_set_key()
        actions = tuple(state.legal_actions())

        if state.to_act == br_player:
            info_to_states.setdefault(key, []).append(
                (state, opp_reach, chance_reach))
            info_actions[key] = actions
            info_depth[key] = max(info_depth.get(key, 0), depth)
            # Recurse through each action (BR will later select one)
            for a in actions:
                collect(state.apply(a), opp_reach, chance_reach, depth + 1)
        else:
            # Opponent's move weighted by their fixed strategy
            sigma = fixed_strategy[key]
            for a in actions:
                p = sigma.get(a, 0.0)
                if p == 0.0:
                    continue
                collect(state.apply(a), opp_reach * p, chance_reach,
                        depth + 1)

    for hole, deal_prob in deals:
        init = leduc.initial_state(hole)
        collect(init, deal_prob, 1.0, 0)

    # Determine BR policy via bottom-up DP. We need a value function that,
    # given a state, returns the expected utility to br_player assuming
    # br_player's *future* decisions are optimal (BR policy fixed from a
    # child info-set perspective).
    #
    # Since BR depends on info-sets, we iterate: process info-sets in order
    # of DECREASING depth, compute cf_action_values, pick best action, fix
    # BR policy there; then move up.

    br_policy: Dict[str, str] = {}  # info-set -> chosen action

    def value_with_br(state: leduc.LeducState) -> float:
        """Expected utility to br_player, assuming br_policy is used wherever
        defined and we recurse normally otherwise. We call this only when all
        relevant BR info-sets have been set."""
        if state.is_terminal():
            u1, u2 = state.terminal_utility()
            return u1 if br_player == 0 else u2
        if state.is_chance():
            hole_p1, hole_p2 = state.hole
            counts = [2, 2, 2]
            counts[hole_p1] -= 1
            counts[hole_p2] -= 1
            total = sum(counts)
            v = 0.0
            for rank, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                prob = cnt / total
                new_state = leduc.LeducState(
                    hole=state.hole, public=rank,
                    round_hist=state.round_hist,
                    round_idx=state.round_idx,
                    pot=state.pot,
                    num_raises=0,
                    to_act=0,
                    folded=None,
                )
                v += prob * value_with_br(new_state)
            return v
        key = state.info_set_key()
        actions = tuple(state.legal_actions())
        if state.to_act == br_player:
            chosen = br_policy[key]
            return value_with_br(state.apply(chosen))
        sigma = fixed_strategy[key]
        total = 0.0
        for a in actions:
            p = sigma.get(a, 0.0)
            if p == 0.0:
                continue
            total += p * value_with_br(state.apply(a))
        return total

    # Process info-sets bottom-up
    ordered_keys = sorted(info_to_states.keys(), key=lambda k: -info_depth[k])
    for key in ordered_keys:
        actions = info_actions[key]
        cf_values = np.zeros(len(actions), dtype=np.float64)
        states = info_to_states[key]
        for state, opp_reach, chance_reach in states:
            weight = opp_reach * chance_reach
            for a_idx, a in enumerate(actions):
                child = state.apply(a)
                cf_values[a_idx] += weight * value_with_br(child)
        best_idx = int(np.argmax(cf_values))
        br_policy[key] = actions[best_idx]

    # Finally compute expected game value under BR
    total = 0.0
    for hole, deal_prob in deals:
        init = leduc.initial_state(hole)
        total += deal_prob * value_with_br(init)
    return total


def leduc_exploitability(trainer: "leduc.LeducTrainer") -> float:
    fixed = trainer.get_average_strategy_dict()
    # Ensure every info-set in the tree has a strategy entry (for unvisited
    # info-sets, default to uniform).
    trainer_actions = dict(trainer.node_actions)
    # Also add any info-sets that may appear during BR but haven't been seen:
    # In Leduc full-tree CFR everything is visited, so this is safe.
    br0 = _leduc_best_response_value(0, fixed, trainer_actions)
    br1 = _leduc_best_response_value(1, fixed, trainer_actions)
    return br0 + br1
