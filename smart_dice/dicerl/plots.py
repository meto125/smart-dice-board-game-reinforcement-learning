"""Matplotlib helpers (static figures for the report)."""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {  # fixed categorical order: entity -> colour, never by rank
    "Q-Learning": "#2a78d6", "SARSA": "#eb6834", "Expected SARSA": "#1baf7a",
    "DQN": "#6250d6", "Random policy": "#e87ba4",
}
REF = "#52514e"   # reference lines (BFS / optimal) in secondary ink

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "axes.edgecolor": "#b9b8b2", "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e6e5e0",
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "legend.frameon": False, "lines.linewidth": 2,
})


def smooth(x: np.ndarray, w: int) -> np.ndarray:
    """Trailing moving average (same length; early points use what exists)."""
    x = np.asarray(x, float)
    c = np.cumsum(np.insert(x, 0, 0.0))
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(0, idx - w)
    return (c[idx] - c[lo]) / (idx - lo)


def band(ax, x, runs: np.ndarray, label: str, color: str, w: int = 50):
    """Mean over seeds (line) with +-1 std band, after smoothing each run."""
    sm = np.array([smooth(r, w) for r in runs])
    m, s = sm.mean(0), sm.std(0)
    ax.plot(x, m, color=color, label=label)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, linewidth=0)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
