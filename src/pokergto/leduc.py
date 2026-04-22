"""Leduc Hold'em: game tree + CFR+ trainer.

Deck: 2 copies of {J, Q, K} = 6 cards (ranks 0, 1, 2; two copies each).
Two betting rounds: preflop (hole cards dealt) and flop (one community card
revealed). Each player antes 1. Fixed bet size: 2 on preflop, 4 on flop.
Max 2 raises per round. Actions: 'c' (check/call), 'r' (bet/raise), 'f'
(fold). We also use '/' as the round separator in the action history.

Hand ranking: pair with community card beats any unpaired hand; among
unpaired hands, higher hole card wins; among paired hands, higher pair wins.

Information set key format:
  "<hole_card>|<public_cards>|<action_history>"
  e.g. "J||cr"  (preflop, J hole, public empty, history 'cr')
  e.g. "Q|K|cc/rc" (flop with K public, history 'cc/rc')

The set of distinct betting sequences is small; we enumerate the game tree
eagerly.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from pokergto.cfr_plus import InfoSetNodePlus


RANK_NAMES = {0: "J", 1: "Q", 2: "K"}
NUM_RANKS = 3
ANTE = 1
BET_SIZE = {0: 2, 1: 4}  # round -> bet size
MAX_RAISES = 2

# The deck: two copies of each rank. We represent as a list of 6 (rank, copy)
# tuples to distinguish otherwise-identical cards during dealing chance events.
DECK: List[Tuple[int, int]] = [(r, c) for r in range(NUM_RANKS) for c in range(2)]


# --------------------------------------------------------------------------- #
#  State
# --------------------------------------------------------------------------- #

class LeducState:
    """Immutable-ish snapshot of a Leduc game state.

    Fields
    ------
    hole : (int, int)
        Hole card rank for P1 and P2.
    public : Optional[int]
        Community card rank, or None if flop not yet dealt.
    round_hist : (str, str)
        Action history for (preflop, flop). Each char in {'c', 'r', 'f'}.
    round_idx : int
        0 = preflop, 1 = flop, 2 = hand over (terminal).
    pot : (int, int)
        Money contributed by (P1, P2), including ante.
    num_raises : int
        Number of raises already made in the current round.
    to_act : int
        Player whose turn it is (0 or 1). Undefined if terminal.
    folded : Optional[int]
        Player index who folded, or None.
    """

    __slots__ = ("hole", "public", "round_hist", "round_idx", "pot",
                 "num_raises", "to_act", "folded")

    def __init__(self, hole: Tuple[int, int], public: Optional[int],
                 round_hist: Tuple[str, str], round_idx: int,
                 pot: Tuple[int, int], num_raises: int, to_act: int,
                 folded: Optional[int]) -> None:
        self.hole = hole
        self.public = public
        self.round_hist = round_hist
        self.round_idx = round_idx
        self.pot = pot
        self.num_raises = num_raises
        self.to_act = to_act
        self.folded = folded

    def is_terminal(self) -> bool:
        return self.folded is not None or self.round_idx >= 2

    def is_chance(self) -> bool:
        """Only chance node we handle in-recursion is the flop deal."""
        return (not self.is_terminal()) and self.round_idx == 1 \
            and self.public is None

    def info_set_key(self) -> str:
        hole_char = RANK_NAMES[self.hole[self.to_act]]
        public_char = RANK_NAMES[self.public] if self.public is not None else ""
        if self.round_idx == 0:
            hist_str = self.round_hist[0]
        else:
            hist_str = self.round_hist[0] + "/" + self.round_hist[1]
        return f"{hole_char}|{public_char}|{hist_str}"

    def legal_actions(self) -> List[str]:
        """Legal actions in order: fold (if facing a bet), check/call, raise."""
        hist = self.round_hist[self.round_idx]
        facing_bet = len(hist) > 0 and hist[-1] == "r"
        actions: List[str] = []
        if facing_bet:
            actions.append("f")
        actions.append("c")
        if self.num_raises < MAX_RAISES:
            actions.append("r")
        return actions

    def apply(self, action: str) -> "LeducState":
        hist = self.round_hist[self.round_idx]
        new_pot = list(self.pot)
        new_num_raises = self.num_raises
        new_folded: Optional[int] = None

        if action == "f":
            new_folded = self.to_act
            new_hist = hist + "f"
            new_round_hist = list(self.round_hist)
            new_round_hist[self.round_idx] = new_hist
            return LeducState(
                hole=self.hole, public=self.public,
                round_hist=(new_round_hist[0], new_round_hist[1]),
                round_idx=self.round_idx,
                pot=(new_pot[0], new_pot[1]),
                num_raises=new_num_raises,
                to_act=1 - self.to_act,
                folded=new_folded,
            )

        if action == "c":
            facing_bet = len(hist) > 0 and hist[-1] == "r"
            if facing_bet:
                # Match opponent's contribution in this round.
                diff = new_pot[1 - self.to_act] - new_pot[self.to_act]
                new_pot[self.to_act] += diff
            new_hist = hist + "c"

            # Check whether round ends.
            # Round ends if: (a) just called a bet, or (b) both players checked
            # (cc with no prior raise).
            round_ended = False
            if facing_bet:
                round_ended = True
            else:
                if new_hist == "cc":
                    round_ended = True

            new_round_hist = list(self.round_hist)
            new_round_hist[self.round_idx] = new_hist

            if round_ended:
                new_round_idx = self.round_idx + 1
                if new_round_idx >= 2:
                    # Hand over -- showdown
                    return LeducState(
                        hole=self.hole, public=self.public,
                        round_hist=(new_round_hist[0], new_round_hist[1]),
                        round_idx=new_round_idx,
                        pot=(new_pot[0], new_pot[1]),
                        num_raises=0,
                        to_act=0,
                        folded=None,
                    )
                # Start flop round; chance node will deal the public card.
                return LeducState(
                    hole=self.hole, public=None,
                    round_hist=(new_round_hist[0], new_round_hist[1]),
                    round_idx=new_round_idx,
                    pot=(new_pot[0], new_pot[1]),
                    num_raises=0,
                    to_act=0,  # P1 acts first on the flop
                    folded=None,
                )

            return LeducState(
                hole=self.hole, public=self.public,
                round_hist=(new_round_hist[0], new_round_hist[1]),
                round_idx=self.round_idx,
                pot=(new_pot[0], new_pot[1]),
                num_raises=new_num_raises,
                to_act=1 - self.to_act,
                folded=None,
            )

        if action == "r":
            facing_bet = len(hist) > 0 and hist[-1] == "r"
            bet = BET_SIZE[self.round_idx]
            if facing_bet:
                diff = new_pot[1 - self.to_act] - new_pot[self.to_act]
                new_pot[self.to_act] += diff + bet
            else:
                new_pot[self.to_act] += bet
            new_num_raises = self.num_raises + 1
            new_hist = hist + "r"
            new_round_hist = list(self.round_hist)
            new_round_hist[self.round_idx] = new_hist
            return LeducState(
                hole=self.hole, public=self.public,
                round_hist=(new_round_hist[0], new_round_hist[1]),
                round_idx=self.round_idx,
                pot=(new_pot[0], new_pot[1]),
                num_raises=new_num_raises,
                to_act=1 - self.to_act,
                folded=None,
            )

        raise ValueError(f"illegal action {action!r}")

    def terminal_utility(self) -> Tuple[float, float]:
        """Return (u_p1, u_p2). Sums to 0."""
        if self.folded is not None:
            winner = 1 - self.folded
            # Winner wins whatever loser contributed (loser's pot).
            loser_contrib = self.pot[self.folded]
            if winner == 0:
                return (float(loser_contrib), -float(loser_contrib))
            return (-float(loser_contrib), float(loser_contrib))

        # Showdown
        assert self.public is not None
        rank = _showdown_rank(self.hole[0], self.hole[1], self.public)
        # rank > 0 => P1 wins; rank < 0 => P2 wins; rank == 0 => chop.
        if rank > 0:
            return (float(self.pot[1]), -float(self.pot[1]))
        if rank < 0:
            return (-float(self.pot[0]), float(self.pot[0]))
        return (0.0, 0.0)


def _showdown_rank(p1: int, p2: int, public: int) -> int:
    """+1 if P1 wins, -1 if P2 wins, 0 chop."""
    p1_pair = (p1 == public)
    p2_pair = (p2 == public)
    if p1_pair and not p2_pair:
        return 1
    if p2_pair and not p1_pair:
        return -1
    if p1_pair and p2_pair:
        # Both paired (only possible if same rank card; impossible here since
        # cards are drawn without replacement in distinct copies but with same
        # rank only if deck allows -- actually possible: e.g. both hold J from
        # different copies, public also J? No: only 2 copies per rank.  So if
        # both players have the pair-rank as hole, the public can't be that
        # rank. Hence this branch is unreachable in practice, but we handle
        # it defensively.)
        return 0
    # Neither paired: compare hole cards.
    if p1 > p2:
        return 1
    if p1 < p2:
        return -1
    return 0


# --------------------------------------------------------------------------- #
#  CFR+ trainer
# --------------------------------------------------------------------------- #

class LeducTrainer:
    """CFR+ solver for Leduc Hold'em via full-tree recursion."""

    def __init__(self) -> None:
        self.nodes: Dict[str, InfoSetNodePlus] = {}
        self.node_actions: Dict[str, Tuple[str, ...]] = {}

    def _get_node(self, key: str, actions: Tuple[str, ...]) -> InfoSetNodePlus:
        node = self.nodes.get(key)
        if node is None:
            node = InfoSetNodePlus(len(actions))
            self.nodes[key] = node
            self.node_actions[key] = actions
        return node

    def _cfr(self, state: LeducState, reach_p1: float, reach_p2: float,
             chance_reach: float, iteration: int) -> np.ndarray:
        """Return a length-2 array of utilities [u_p1, u_p2]."""
        if state.is_terminal():
            u1, u2 = state.terminal_utility()
            return np.array([u1, u2], dtype=np.float64)

        if state.is_chance():
            # Deal a community card from the remaining deck. Enumerate all
            # remaining cards and average uniformly (they are equally likely).
            hole_p1, hole_p2 = state.hole
            # Count remaining copies per rank
            counts = [2, 2, 2]
            counts[hole_p1] -= 1
            counts[hole_p2] -= 1
            total = sum(counts)
            result = np.zeros(2, dtype=np.float64)
            for rank, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                prob = cnt / total
                new_state = LeducState(
                    hole=state.hole, public=rank,
                    round_hist=state.round_hist,
                    round_idx=state.round_idx,
                    pot=state.pot,
                    num_raises=0,
                    to_act=0,
                    folded=None,
                )
                result += prob * self._cfr(
                    new_state, reach_p1, reach_p2,
                    chance_reach * prob, iteration,
                )
            return result

        player = state.to_act
        actions = tuple(state.legal_actions())
        key = state.info_set_key()
        node = self._get_node(key, actions)

        strategy = node.current_strategy()
        own_reach = reach_p1 if player == 0 else reach_p2
        node.update_strategy(strategy, own_reach, iteration)

        action_utilities_p1 = np.zeros(len(actions), dtype=np.float64)
        node_utilities = np.zeros(2, dtype=np.float64)
        for a_idx, a in enumerate(actions):
            next_state = state.apply(a)
            if player == 0:
                u = self._cfr(
                    next_state,
                    reach_p1 * strategy[a_idx], reach_p2,
                    chance_reach, iteration,
                )
            else:
                u = self._cfr(
                    next_state,
                    reach_p1, reach_p2 * strategy[a_idx],
                    chance_reach, iteration,
                )
            action_utilities_p1[a_idx] = u[0]
            node_utilities += strategy[a_idx] * u

        # Utility to the acting player per action
        sign = 1.0 if player == 0 else -1.0
        action_utilities_player = sign * action_utilities_p1 + (
            sign * 0.0 if player == 0 else 0.0)
        # Actually, utility to player at this node per action is
        # u[a_idx, player]. We only tracked P1 above; reconstruct P2 utility
        # from the pot-sum invariant (u1 + u2 = 0).
        if player == 0:
            action_utils_for_acting = action_utilities_p1
        else:
            action_utils_for_acting = -action_utilities_p1

        node_util_for_acting = float(strategy @ action_utils_for_acting)
        cf_reach = (reach_p2 if player == 0 else reach_p1) * chance_reach
        node.update_regret(action_utils_for_acting, node_util_for_acting, cf_reach)

        return node_utilities

    def _deal_deals(self) -> List[Tuple[Tuple[int, int], float]]:
        """All distinct hole-card deals with their probabilities.

        We enumerate over ordered rank pairs (p1_rank, p2_rank) and compute
        the probability accounting for the 2 copies per rank.
        """
        out: List[Tuple[Tuple[int, int], float]] = []
        total = 6 * 5  # ways to deal 2 distinct cards in order
        for r1 in range(NUM_RANKS):
            for r2 in range(NUM_RANKS):
                if r1 == r2:
                    # Both players hold rank r1: 2 copies, 2*1 ordered ways
                    ways = 2 * 1
                else:
                    # 2 copies of r1 for P1, 2 copies of r2 for P2 = 4 ways
                    ways = 2 * 2
                prob = ways / total
                if prob > 0:
                    out.append(((r1, r2), prob))
        return out

    def train(self, iterations: int, rng: np.random.Generator | None = None,
              exploitability_every: int = 0,
              verbose: bool = False) -> List[Tuple[int, float]]:
        """Run CFR+ for `iterations` iterations.

        Returns a list of (iteration, exploitability) tuples if
        `exploitability_every > 0`, otherwise an empty list.
        """
        if rng is None:
            rng = np.random.default_rng(0)
        deals = self._deal_deals()

        log: List[Tuple[int, float]] = []
        for t in range(1, iterations + 1):
            for hole, prob in deals:
                init = LeducState(
                    hole=hole, public=None,
                    round_hist=("", ""),
                    round_idx=0,
                    pot=(ANTE, ANTE),
                    num_raises=0,
                    to_act=0,
                    folded=None,
                )
                self._cfr(init, prob, prob, 1.0, t)

            if exploitability_every > 0 and (
                t == 1 or t == iterations or t % exploitability_every == 0
            ):
                from pokergto.best_response import leduc_exploitability
                expl = leduc_exploitability(self)
                log.append((t, expl))
                if verbose:
                    print(f"iter {t:>6}: exploitability = {expl:+.5f}")
            elif verbose and t % max(1, iterations // 10) == 0:
                print(f"iter {t:>6}")
        return log

    def get_average_strategy_dict(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for k, node in self.nodes.items():
            avg = node.average_strategy()
            actions = self.node_actions[k]
            out[k] = {actions[i]: float(avg[i]) for i in range(len(actions))}
        return out


# --------------------------------------------------------------------------- #
#  Enumeration utilities
# --------------------------------------------------------------------------- #

def initial_deals() -> List[Tuple[Tuple[int, int], float]]:
    """Public copy for other modules (best_response)."""
    out: List[Tuple[Tuple[int, int], float]] = []
    total = 6 * 5
    for r1 in range(NUM_RANKS):
        for r2 in range(NUM_RANKS):
            if r1 == r2:
                ways = 2 * 1
            else:
                ways = 2 * 2
            prob = ways / total
            if prob > 0:
                out.append(((r1, r2), prob))
    return out


def initial_state(hole: Tuple[int, int]) -> LeducState:
    return LeducState(
        hole=hole, public=None,
        round_hist=("", ""),
        round_idx=0,
        pot=(ANTE, ANTE),
        num_raises=0,
        to_act=0,
        folded=None,
    )


# --------------------------------------------------------------------------- #
#  CLI entry point
# --------------------------------------------------------------------------- #

def _cli() -> None:
    parser = argparse.ArgumentParser(description="Train CFR+ on Leduc Hold'em.")
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=str,
                        default="results/leduc_strategy.json")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    trainer = LeducTrainer()
    trainer.train(args.iterations, rng=rng, verbose=True,
                  exploitability_every=max(1, args.iterations // 20))
    avg = trainer.get_average_strategy_dict()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(avg, indent=2, sort_keys=True))
    print(f"Saved strategy to {out_path}")


if __name__ == "__main__":
    _cli()
