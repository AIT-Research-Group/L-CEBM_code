"""Probability map plotting."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.visualization.plot_style import apply_plot_theme, continuous_cmap, sns


def plot_probability_map(prob: np.ndarray, xedges: np.ndarray, yedges: np.ndarray, thresholds: dict[str, float], path: str | Path) -> None:
    """Plot probability heatmap and histogram contour thresholds."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    apply_plot_theme()
    fig, ax = plt.subplots(figsize=(7, 6))
    extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
    cmap = continuous_cmap("mako")
    heatmap = ax.imshow(prob, origin="lower", extent=extent, cmap=cmap, aspect="auto")
    prob_max = float(np.max(prob)) if prob.size else 0.0
    levels = sorted(set(v for v in thresholds.values() if 0 < v < prob_max))
    if levels:
        xs = 0.5 * (xedges[:-1] + xedges[1:])
        ys = 0.5 * (yedges[:-1] + yedges[1:])
        ax.contour(xs, ys, prob, levels=levels, colors="white", linewidths=1)
    fig.colorbar(heatmap, ax=ax, label="Probability mass")
    if sns is not None:
        sns.despine(ax=ax, left=False, bottom=False)
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_title("SAR probability map")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
