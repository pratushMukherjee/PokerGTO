# CLAUDE.md

Notes for future Claude Code sessions working on this repo.

## What the project is

A small, self-contained CFR solver for simplified poker. Two games are
implemented: Kuhn Poker (vanilla CFR) and Leduc Hold'em (CFR+). Portfolio
project targeted at quant trading internships.

## Layout

- `src/pokergto/cfr.py` — vanilla CFR primitives (`InfoSetNode`).
- `src/pokergto/cfr_plus.py` — CFR+ primitives (`InfoSetNodePlus`);
  non-negative regret floor + linear averaging.
- `src/pokergto/kuhn.py` — Kuhn game-tree traversal + `KuhnTrainer`.
  Full-tree recursion over all 6 deals per iteration.
- `src/pokergto/leduc.py` — Leduc state representation (`LeducState`) +
  `LeducTrainer`. Deals the flop via a chance node inside the recursion.
- `src/pokergto/best_response.py` — exact BR / exploitability for both
  games.
- `src/pokergto/tournament.py` — head-to-head sampling.
- `src/pokergto/viz.py` — matplotlib (Agg backend).
- `scripts/train_kuhn.py` / `scripts/train_leduc.py` — CLI training + plots.
- `tests/` — pytest suite (24 tests). All must pass.

## Running things

```bash
pytest -q                              # all tests
python scripts/train_kuhn.py           # 100k iters, ~15 s
python scripts/train_leduc.py          # 10k iters, ~90 s
python -m pokergto.kuhn                # CLI entry
python -m pokergto.leduc               # CLI entry
```

Tests rely on `conftest.py` inserting `src/` into sys.path so the package
is importable. `pyproject.toml` also sets `pythonpath = ["src"]`.

## Non-obvious design choices

1. **Kuhn CFR utility convention.** The recursion returns the P1-perspective
   utility but flips the sign internally when computing counterfactual
   values for P2. This keeps the regret-matching signs consistent.

2. **Leduc utility convention.** The recursion returns a length-2 array
   `[u_p1, u_p2]` at every node. The acting player's counterfactual
   utility is recovered by `sign * u_p1`, relying on the zero-sum
   invariant.

3. **Leduc BR computation** does NOT use recursive max per state, because
   BR must be a single action *per info-set* across all states sharing
   that info-set. Instead we enumerate all reachable (state, opp_reach,
   chance_reach) tuples grouped by info-set key, then process info-sets
   bottom-up by depth, choosing the argmax action given already-fixed
   deeper decisions.

4. **Chance nodes** are implicit in Kuhn (we average over the 6 deals per
   iteration) and explicit in Leduc for the flop deal (handled via
   `LeducState.is_chance()`).

5. **Nash family in Kuhn.** CFR converges to *some* member of the family
   parameterised by alpha in [0, 1/3]. The Kuhn test extracts alpha from
   three independent slots (P1-J-open, P1-K-open, P1-Q-pb) and checks that
   they agree and lie within [0, 1/3] + tolerance. Do not hard-code
   alpha = 1/3 -- CFR typically converges to alpha ≈ 0.22 from uniform
   init.

## Pitfalls to avoid

- Do NOT compute best response by recursively taking the max at each state
  without info-set grouping -- that gives an omniscient-opponent BR, which
  is strictly better than the actual best response and inflates
  exploitability.
- Do NOT forget to use the *average* strategy for exploitability; the
  current-iteration strategy does not converge to Nash.
- Matplotlib must use the `Agg` backend (set in `viz.py`) so
  CI/headless runs work on Windows.
- `matplotlib.use("Agg")` must be set **before** importing `pyplot`.

## Extending the project

To add a new game:

1. Create `src/pokergto/<game>.py` with a `State`-like object supporting
   `is_terminal`, `is_chance`, `legal_actions`, `apply`, `info_set_key`,
   `terminal_utility`.
2. Implement a trainer that instantiates `InfoSetNode` (or
   `InfoSetNodePlus` for CFR+) per info-set and recurses.
3. Add a BR routine in `best_response.py` following the Leduc pattern
   (bottom-up info-set DP).
4. Write tests and a training script.
