"""Train CFR+ on Leduc Hold'em: 10k iters, save strategy JSON + plot."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pokergto.best_response import leduc_exploitability  # noqa: E402
from pokergto.leduc import LeducTrainer  # noqa: E402
from pokergto.viz import plot_convergence  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoints", type=int, default=18)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    trainer = LeducTrainer()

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
        delta = ckpt - cur_iter
        if delta <= 0:
            continue
        trainer.train(delta, rng=rng, verbose=False)
        cur_iter = ckpt
        expl = leduc_exploitability(trainer)
        log.append((cur_iter, expl))
        elapsed = time.time() - start
        print(f"iter {cur_iter:>6}: exploitability = {expl:.6f}"
              f"   (elapsed {elapsed:.1f}s)")

    if cur_iter < args.iterations:
        trainer.train(args.iterations - cur_iter, rng=rng, verbose=False)
        cur_iter = args.iterations
        expl = leduc_exploitability(trainer)
        log.append((cur_iter, expl))

    avg_dict = trainer.get_average_strategy_dict()
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / "leduc_strategy.json").write_text(
        json.dumps(avg_dict, indent=2, sort_keys=True)
    )

    plot_convergence(log,
                     title=f"Leduc Hold'em CFR+ convergence ({args.iterations} iters)",
                     out_path=results_dir / "leduc_convergence.png")

    print()
    print(f"Final exploitability: {log[-1][1]:.6f}")
    print(f"Saved: {results_dir / 'leduc_strategy.json'}")
    print(f"Saved: {results_dir / 'leduc_convergence.png'}")


if __name__ == "__main__":
    main()
