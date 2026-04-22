# PokerGTO

A Counterfactual Regret Minimisation (CFR) solver for simplified poker
games. PokerGTO computes approximate Nash-equilibrium strategies for
**Kuhn Poker** (vanilla CFR) and **Leduc Hold'em** (CFR+) and lets bots
play head-to-head.

## Features

- Vanilla **CFR** implementation with full-tree recursion, regret matching,
  and strategy averaging
- **CFR+** variant (Tammelin 2015) for Leduc: non-negative regret floor +
  linear iteration-weighted averaging
- Exact **best-response** and **exploitability** computation for both games
- **Tournament** module for head-to-head simulation of two strategies
- **Matplotlib visualisations** of convergence (log-log) and learned
  strategy distributions
- Pytest suite verifying convergence into the known Kuhn Nash family and
  monotone exploitability decrease for Leduc CFR+

## Architecture

```
src/pokergto/
    cfr.py            -- Generic InfoSetNode, regret matching, averaging
    cfr_plus.py       -- CFR+ variant with regret flooring + linear avg
    kuhn.py           -- Kuhn Poker tree, trainer, and CLI
    leduc.py          -- Leduc Hold'em tree and CFR+ trainer
    best_response.py  -- Exact BR computation -> exploitability
    tournament.py     -- Head-to-head simulator
    viz.py            -- Convergence / strategy-bar plots
```

The game-specific modules own the game-tree traversal; the CFR modules only
hold the per-info-set bookkeeping (regrets, cumulative strategy). This
split makes it straightforward to add a third game: implement the
`apply`/`is_terminal`/`info_set_key` surface and reuse the CFR primitives.

## Quickstart

```bash
# Install deps (already present in the dev environment)
pip install -r requirements.txt

# Train Kuhn (100k iters; generates convergence plot + strategy JSON)
python scripts/train_kuhn.py

# Train Leduc (10k iters of CFR+)
python scripts/train_leduc.py

# Run the full test suite
pytest -q
```

The training scripts write artefacts into `results/`:
- `kuhn_strategy.json`, `kuhn_convergence.png`, `kuhn_strategy.png`
- `leduc_strategy.json`, `leduc_convergence.png`

## Kuhn Poker equilibrium

Deck = {J, Q, K}, each player antes 1 and is dealt one private card.
Actions: pass/check (`p`) and bet/call (`b`). The known Nash family is
parameterised by alpha in [0, 1/3]:

| Info set                       | Action probability   |
|--------------------------------|----------------------|
| P1, J, opening                 | bet with prob alpha  |
| P1, Q, opening                 | check always         |
| P1, K, opening                 | bet with prob 3 alpha|
| P1, J, after check-raised      | fold always          |
| P1, Q, after check-raised      | call with alpha+1/3  |
| P1, K, after check-raised      | call always          |
| P2, J, after check             | bet with prob 1/3    |
| P2, Q, after check             | check always         |
| P2, K, after check             | bet always           |
| P2, J, facing bet              | fold always          |
| P2, Q, facing bet              | call with prob 1/3   |
| P2, K, facing bet              | call always          |

Running `python scripts/train_kuhn.py` converges to a member of this
family. The game value to P1 at equilibrium is -1/18 ≈ -0.0556.

### Sample output

```
Final exploitability: 0.001265
  J:          p=0.7800  b=0.2200          # alpha ≈ 0.22
  J:b         p=1.0000  b=0.0000
  J:p         p=0.6682  b=0.3318          # P2 bluff ≈ 1/3
  J:pb        p=1.0000  b=0.0000
  K:          p=0.3370  b=0.6630          # 3 * alpha ≈ 0.66
  K:b         p=0.0000  b=1.0000
  K:p         p=0.0000  b=1.0000
  K:pb        p=0.0000  b=1.0000
  Q:          p=1.0000  b=0.0000
  Q:b         p=0.6641  b=0.3359          # call ≈ 1/3
  Q:p         p=1.0000  b=0.0000
  Q:pb        p=0.4447  b=0.5553          # call ≈ alpha + 1/3
```

## Leduc Hold'em

Deck = 2 copies of each of {J, Q, K} (6 cards). Two betting rounds:
preflop (hole cards dealt), flop (one community card). Each player antes
1. Fixed bet size: 2 on preflop, 4 on flop. Max 2 raises per round.
Showdown: pair with community card beats high card; if no pair, highest
hole card wins.

CFR+ converges significantly faster than vanilla CFR on Leduc. After 10k
iterations, exploitability typically drops below 0.02.

## Implementation notes

- **Per-info-set arrays** are `np.ndarray[float64]`; game-tree traversal is
  Python recursion. For Kuhn and Leduc that is fast enough (Kuhn: 100k
  iters ≈ 15 s; Leduc CFR+: 10k iters ≈ 90 s on a laptop).
- The **average** strategy (not the current one) is what converges to
  Nash. Average-strategy computation uses the own-reach-weighted sum, or
  iteration-weighted for CFR+.
- **Exploitability** is computed exactly by enumerating BR policies in Kuhn
  (6 info-sets -> 64 policies) and by a bottom-up info-set DP in Leduc.
- Info-set keys: Kuhn uses `"<card>:<history>"`; Leduc uses
  `"<hole>|<public>|<round0>/<round1>"`.

## Repo layout

```
PokerGTO/
    src/pokergto/       core package
    tests/              pytest suite
    scripts/            training entry points
    results/            generated plots + strategy JSON
    README.md
    CLAUDE.md           notes for future agent sessions
    project_plan.md
    requirements.txt
    pyproject.toml
```

## License

MIT (implied -- personal project for a portfolio submission).
