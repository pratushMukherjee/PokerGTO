"""Matplotlib visualisations: convergence (log-log) and strategy bars."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_convergence(
    log: List[Tuple[int, float]],
    title: str,
    out_path: Path,
) -> None:
    """Log-log plot of exploitability vs iteration count."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xs = [t for t, _ in log]
    ys = [max(v, 1e-12) for _, v in log]  # avoid log(0)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(xs, ys, marker="o", linewidth=2, markersize=4)
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Exploitability")
    ax.set_title(title)
    ax.grid(True, which="both", ls=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_strategy_bars(
    strategy: Dict[str, Dict[str, float]],
    title: str,
    out_path: Path,
    info_set_order: List[str] | None = None,
) -> None:
    """Stacked-bar plot: each info-set on the x-axis, action probabilities
    stacked vertically."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    keys = info_set_order or sorted(strategy.keys())
    # Collect the union of actions
    all_actions: List[str] = []
    for k in keys:
        for a in strategy[k].keys():
            if a not in all_actions:
                all_actions.append(a)
    n = len(keys)
    bottom = np.zeros(n, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(max(7, 0.4 * n), 5))
    for a in all_actions:
        vals = np.array([strategy[k].get(a, 0.0) for k in keys],
                        dtype=np.float64)
        ax.bar(keys, vals, bottom=bottom, label=a)
        bottom += vals
    ax.set_ylabel("Probability")
    ax.set_title(title)
    ax.set_ylim(0, 1)
    ax.legend(title="Action", loc="upper right")
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
