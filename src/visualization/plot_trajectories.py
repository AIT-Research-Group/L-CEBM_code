"""Trajectory plotting."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.visualization.plot_style import apply_plot_theme, color_sequence, sns


def plot_trajectories(x_past: torch.Tensor, x_future: torch.Tensor, pred: torch.Tensor, path: str | Path, title: str = "SAR drift forecast") -> None:
    """Plot observed, true, and predicted trajectories for the first sample."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    past = x_past.detach().cpu()[0, :, 0:2]
    future = x_future.detach().cpu()[0]
    ens = pred.detach().cpu()[0]
    apply_plot_theme()
    fig, ax = plt.subplots(figsize=(7, 6))
    palette = color_sequence("crest", max(ens.shape[0], 3))
    for k in range(ens.shape[0]):
        x = ens[k, :, 0].numpy()
        y = ens[k, :, 1].numpy()
        if sns is not None:
            sns.lineplot(x=x, y=y, ax=ax, color=palette[k % len(palette)], alpha=0.22, linewidth=1, legend=False)
        else:
            ax.plot(x, y, color=palette[k % len(palette)], alpha=0.22, linewidth=1)
    if sns is not None:
        sns.lineplot(x=past[:, 0].numpy(), y=past[:, 1].numpy(), ax=ax, color="black", marker="o", linewidth=2, label="observed")
        sns.lineplot(x=future[:, 0].numpy(), y=future[:, 1].numpy(), ax=ax, color="#c43d2f", linestyle="--", linewidth=2, label="future truth")
    else:
        ax.plot(past[:, 0], past[:, 1], "ko-", label="observed", linewidth=2)
        ax.plot(future[:, 0], future[:, 1], "r--", label="future truth", linewidth=2)
    ax.axis("equal")
    ax.set_title(title)
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
