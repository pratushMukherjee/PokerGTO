"""Train CFR on Kuhn Poker: 100k iters, save strategy JSON + convergence plot."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# Make "src" importable when running the script directly.
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pokergto.best_response import kuhn_exploitability  # noqa: E402
from pokergto.kuhn import KuhnTrainer  # noqa: E402
from pokergto.viz import plot_convergence, plot_strategy_bars  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoints", type=int, default=40,
                        help="Number of exploitability checkpoints.")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    trainer = KuhnTrainer()

    # Logarithmically spaced checkpoints for a nicer log-log curve.
    checkpoints = sorted({
        int(x) for x in np.unique(
            np.round(np.logspace(0, np.log10(args.iterations), args.checkpoints))
            .astype(int)
        )
        if 1 <= int(x) <= args.iterations
    })

    log: list[tuple[int, float]] = []
    start = time.time()
    cur_iter = 0
    for ckpt in checkpoints:
        # Train up to the next checkpoint.
        delta = ckpt - cur_iter
        if delta <= 0:
            continue
        trainer.train(delta, rng=rng, verbose=False)
        cur_iter = ckpt
        avg = {k: np.array([v[a] for a in ("p", "b")])
               for k, v in trainer.get_average_strategy_dict().items()}
        # Ensure all info-sets are present; unseen info-sets default to uniform.
        from pokergto.kuhn import all_info_sets, NUM_ACTIONS
        for k in all_info_sets():
            if k not in avg:
                avg[k] = np.full(NUM_ACTIONS, 1.0 / NUM_ACTIONS)
        expl = kuhn_exploitability(avg)
        log.append((cur_iter, expl))
        elapsed = time.time() - start
        print(f"iter {cur_iter:>7}: exploitability = {expl:.6f}"
              f"   (elapsed {elapsed:.1f}s)")

    # Finish any remaining iterations.
    if cur_iter < args.iterations:
        trainer.train(args.iterations - cur_iter, rng=rng, verbose=False)
        cur_iter = args.iterations
        avg = {k: np.array([v[a] for a in ("p", "b")])
               for k, v in trainer.get_average_strategy_dict().items()}
        from pokergto.kuhn import all_info_sets, NUM_ACTIONS
        for k in all_info_sets():
            if k not in avg:
                avg[k] = np.full(NUM_ACTIONS, 1.0 / NUM_ACTIONS)
        expl = kuhn_exploitability(avg)
        log.append((cur_iter, expl))

    # Save strategy
    avg_dict = trainer.get_average_strategy_dict()
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / "kuhn_strategy.json").write_text(
        json.dumps(avg_dict, indent=2, sort_keys=True)
    )

    # Plots
    plot_convergence(log,
                     title=f"Kuhn Poker CFR convergence ({args.iterations} iters)",
                     out_path=results_dir / "kuhn_convergence.png")
    plot_strategy_bars(avg_dict,
                       title="Kuhn Poker: average CFR strategy",
                       out_path=results_dir / "kuhn_strategy.png")

    # Summary
    print()
    print("Final average strategy:")
    for k in sorted(avg_dict):
        sig = avg_dict[k]
        print(f"  {k:10s}  p={sig['p']:.4f}  b={sig['b']:.4f}")
    print()
    print(f"Final exploitability: {log[-1][1]:.6f}")
    print(f"Saved: {results_dir / 'kuhn_strategy.json'}")
    print(f"Saved: {results_dir / 'kuhn_convergence.png'}")
    print(f"Saved: {results_dir / 'kuhn_strategy.png'}")


if __name__ == "__main__":
    main()
