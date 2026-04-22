# PokerGTO Project Plan

## Goal

Demonstrate strong applied-probability + game-theory + software engineering
chops for a Susquehanna International Group quant internship application.
Susquehanna was founded by poker players and routinely uses game theory;
a correct, well-tested CFR solver is the canonical signal.

## Scope

- **Vanilla CFR** on **Kuhn Poker** (converges to the textbook Nash family).
- **CFR+** on **Leduc Hold'em** (standard small test-bed for more serious
  poker solvers).
- Best-response / exploitability evaluation for both.
- Head-to-head tournament runner between two fixed strategies.
- Matplotlib plots: convergence (log-log) + strategy bars.

## Non-goals

- No deep RL / Deep-CFR / neural policy approximators.
- No stack management / no-limit betting abstractions.
- No GUI or replay server; CLI + JSON + PNG is enough for the portfolio.

## Deliverables

- [x] Correct CFR + CFR+ implementations in `src/pokergto/`
- [x] Kuhn and Leduc game-tree traversals
- [x] Exact exploitability for both
- [x] 24 passing pytest tests, including convergence into the Nash family
      and monotone exploitability decrease for Leduc CFR+
- [x] 100k-iter Kuhn and 10k-iter Leduc training runs producing strategy
      JSONs and convergence PNGs under `results/`
- [x] README with theory + usage + sample output
- [x] CLAUDE.md with future-agent notes

## Timeline

This project was built in a single session. The target was:
- Kuhn solves to exploitability < 0.005 in < 30 s (actual: 0.0013 in 16 s).
- Leduc solves to exploitability < 0.05 in < 3 min (actual: 0.020 in 93 s).

## Future work (if continuing)

- External sampling / Monte-Carlo CFR for scalability.
- Abstraction / bucketing for hold'em subgames.
- Deep-CFR neural fits.
- Best-response gap diagnostics broken out per info-set for strategy
  debugging.
