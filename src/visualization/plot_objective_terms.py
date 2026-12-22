"""Plots for objective components and LB-EBM diagnostics."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.visualization.plot_style import apply_plot_theme, color_sequence, continuous_cmap, sns


def _read_epoch_means(csv_path: str | Path) -> dict[str, list[float]]:
    path = Path(csv_path)
    if not path.exists():
        return {}
    rows: dict[int, dict[str, list[float]]] = {}
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            epoch = int(row["epoch"])
            rows.setdefault(epoch, {})
            for key, val in row.items():
                if key in {"epoch", "step", "split"} or val == "":
                    continue
                rows[epoch].setdefault(key, []).append(float(val))
    out: dict[str, list[float]] = {"epoch": sorted(rows)}
    for epoch in out["epoch"]:
        for key, vals in rows[epoch].items():
            out.setdefault(key, []).append(sum(vals) / max(len(vals), 1))
    return out


def plot_total_loss_components(csv_path: str | Path, out_path: str | Path) -> None:
    """Plot plan, prediction, KL, EBM, physics, and map losses over epochs."""
    data = _read_epoch_means(csv_path)
    if not data:
        return
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    apply_plot_theme()
    fig, ax = plt.subplots(figsize=(8, 5))
    keys = ["loss_plan", "loss_pred", "loss_kl", "loss_ebm", "loss_phys", "loss_map"]
    palette = color_sequence("deep", len(keys))
    for idx, key in enumerate(keys):
        if key in data:
            if sns is not None:
                sns.lineplot(x=data["epoch"], y=data[key], marker="o", label=key, ax=ax, color=palette[idx])
            else:
                ax.plot(data["epoch"], data[key], marker="o", label=key, color=palette[idx])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_energy_gap_curve(csv_path: str | Path, out_path: str | Path) -> None:
    """Plot positive energy, negative energy, and energy gap over epochs."""
    data = _read_epoch_means(csv_path)
    if not data:
        return
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    apply_plot_theme()
    fig, ax = plt.subplots(figsize=(8, 5))
    keys = ["energy_pos_mean", "energy_neg_mean", "energy_gap"]
    palette = color_sequence("flare", len(keys))
    for idx, key in enumerate(keys):
        if key in data:
            if sns is not None:
                sns.lineplot(x=data["epoch"], y=data[key], marker="o", label=key, ax=ax, color=palette[idx])
            else:
                ax.plot(data["epoch"], data[key], marker="o", label=key, color=palette[idx])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Energy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


@torch.no_grad()
def plot_latent_energy_positive_negative(model: torch.nn.Module, h: torch.Tensor, z_pos: torch.Tensor, z_neg: torch.Tensor, out_path: str | Path) -> None:
    """For latent_dim=2, plot energy contours with positive and negative samples."""
    if model.ebm.latent_dim != 2:
        return
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    xs = torch.linspace(-3, 3, 80, device=h.device)
    ys = torch.linspace(-3, 3, 80, device=h.device)
    xx, yy = torch.meshgrid(xs, ys, indexing="ij")
    z_grid = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1).unsqueeze(0)
    energy = model.ebm.energy(z_grid, h[:1]).reshape(80, 80).detach().cpu()
    zp = z_pos.detach().cpu()
    zn = z_neg.detach().cpu().reshape(-1, 2)
    apply_plot_theme()
    fig, ax = plt.subplots(figsize=(6, 5))
    contour = ax.contourf(xx.cpu(), yy.cpu(), energy, levels=30, cmap=continuous_cmap("rocket"), alpha=0.9)
    if sns is not None:
        sns.scatterplot(x=zn[:, 0].numpy(), y=zn[:, 1].numpy(), s=22, color="cyan", edgecolor="black", linewidth=0.3, label="negative Langevin", ax=ax)
        sns.scatterplot(x=zp[:, 0].numpy(), y=zp[:, 1].numpy(), s=38, color="white", edgecolor="black", linewidth=0.5, label="positive posterior", ax=ax)
    else:
        ax.scatter(zn[:, 0], zn[:, 1], s=18, c="cyan", edgecolors="black", linewidths=0.3, label="negative Langevin")
        ax.scatter(zp[:, 0], zp[:, 1], s=35, c="white", edgecolors="black", linewidths=0.5, label="positive posterior")
    fig.colorbar(contour, ax=ax, label="Energy")
    ax.set_xlabel("z1")
    ax.set_ylabel("z2")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
