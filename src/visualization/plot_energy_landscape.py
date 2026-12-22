"""Latent energy landscape plotting."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.visualization.plot_style import apply_plot_theme, continuous_cmap


@torch.no_grad()
def plot_energy_landscape(model: torch.nn.Module, h: torch.Tensor, path: str | Path, lim: float = 3.0, n: int = 60) -> None:
    """Plot a 2D energy landscape when latent_dim is two."""
    if model.ebm.latent_dim != 2:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    xs = torch.linspace(-lim, lim, n, device=h.device)
    ys = torch.linspace(-lim, lim, n, device=h.device)
    xx, yy = torch.meshgrid(xs, ys, indexing="ij")
    z = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1).unsqueeze(0)
    e = model.ebm.energy(z, h[:1]).reshape(n, n).detach().cpu().numpy()
    apply_plot_theme()
    fig, ax = plt.subplots(figsize=(6, 5))
    contour = ax.contourf(xx.cpu().numpy(), yy.cpu().numpy(), e, levels=30, cmap=continuous_cmap("rocket"))
    fig.colorbar(contour, ax=ax, label="Energy")
    ax.set_xlabel("z1")
    ax.set_ylabel("z2")
    ax.set_title("Latent energy landscape")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
