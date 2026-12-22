"""Latent energy landscape figure for the LB-EBM."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .figure_style import add_demo_watermark, apply_figure_style, save_figure, title_with_mode


def _pca_basis(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = points.mean(axis=0)
    centered = points - mean[None, :]
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    basis = vh[:2].T
    return mean, basis


def plot_latent_energy_landscape(
    model: Any,
    batch: Any,
    config: dict[str, Any],
    output_dir: str | None = None,
    ax: plt.Axes | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Visualize latent-space energy and sample geometry."""
    apply_figure_style()
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(7.0, 6.0))
    else:
        fig = ax.figure
    assert ax is not None
    demo_mode = bool(config.get("demo_mode", False))
    meta: dict[str, Any] = {"available": False}

    if batch is None:
        ax.axis("off")
        ax.text(0.5, 0.5, "Latent energy inputs unavailable", ha="center", va="center", fontsize=11, weight="bold")
    elif isinstance(batch, dict) and "latent_demo" in batch:
        demo = batch["latent_demo"]
        xx = np.asarray(demo["grid_x"])
        yy = np.asarray(demo["grid_y"])
        energy = np.asarray(demo["energy"])
        z_pos = np.asarray(demo["z_pos"])
        z_neg = np.asarray(demo["z_neg"])
        z_samples = np.asarray(demo["z_samples"])
        image = ax.contourf(xx, yy, energy, levels=24, cmap="magma_r")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03, label="Energy")
        ax.scatter(z_pos[:, 0], z_pos[:, 1], s=22, color="#2c7f5e", label="Positive posterior beliefs")
        ax.scatter(z_neg[:, 0], z_neg[:, 1], s=18, color="#e45756", label="Negative Langevin samples")
        ax.scatter(z_samples[:, 0], z_samples[:, 1], s=18, facecolors="none", edgecolors="#4c78a8", label="Model sampled beliefs")
        ax.set_xlabel("Latent axis 1")
        ax.set_ylabel("Latent axis 2")
        ax.legend(frameon=False, loc="upper right")
        meta["available"] = True
        meta["projection"] = "Synthetic 2D latent space"
    else:
        import torch

        model.eval()
        with torch.no_grad():
            out = model(batch)
        z_pos = out.get("z_pos")
        z_neg = out.get("z_neg")
        z_samples = out.get("z_samples")
        h = out.get("h")
        if z_samples is None or h is None:
            ax.axis("off")
            ax.text(0.5, 0.5, "Latent samples unavailable", ha="center", va="center", fontsize=11, weight="bold")
        else:
            z_samples_np = z_samples[0].detach().cpu().numpy()
            z_pos_np = z_pos[0:1].detach().cpu().numpy() if z_pos is not None else z_samples_np[:1]
            z_neg_np = z_neg[0].detach().cpu().numpy() if z_neg is not None else z_samples_np[: min(8, len(z_samples_np))]
            all_points = np.concatenate([z_samples_np, z_pos_np, z_neg_np], axis=0)
            mean, basis = _pca_basis(all_points)
            proj_samples = (z_samples_np - mean) @ basis
            proj_pos = (z_pos_np - mean) @ basis
            proj_neg = (z_neg_np - mean) @ basis
            mins = np.min(np.concatenate([proj_samples, proj_pos, proj_neg], axis=0), axis=0) - 0.8
            maxs = np.max(np.concatenate([proj_samples, proj_pos, proj_neg], axis=0), axis=0) + 0.8
            xs = np.linspace(mins[0], maxs[0], 80)
            ys = np.linspace(mins[1], maxs[1], 80)
            grid = np.stack(np.meshgrid(xs, ys, indexing="xy"), axis=-1).reshape(-1, 2)
            grid_z = mean[None, :] + grid @ basis.T
            h_single = h[0:1]
            z_grid = torch.from_numpy(grid_z.astype(np.float32)).to(h_single.device).unsqueeze(0)
            energy = model.ebm.energy(z_grid, h_single).squeeze(0).detach().cpu().numpy().reshape(len(ys), len(xs))
            image = ax.contourf(xs, ys, energy, levels=24, cmap="magma_r")
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03, label="Energy")
            ax.scatter(proj_pos[:, 0], proj_pos[:, 1], s=28, color="#2c7f5e", label="Positive posterior beliefs")
            ax.scatter(proj_neg[:, 0], proj_neg[:, 1], s=20, color="#e45756", label="Negative Langevin samples")
            ax.scatter(proj_samples[:, 0], proj_samples[:, 1], s=22, facecolors="none", edgecolors="#4c78a8", label="Model sampled beliefs")
            ax.set_xlabel("Projected latent axis 1")
            ax.set_ylabel("Projected latent axis 2")
            ax.legend(frameon=False, loc="upper right")
            meta["available"] = True
            meta["projection"] = "PCA projection of latent beliefs" if z_samples_np.shape[1] > 2 else "Native 2D latent space"

    if created_fig:
        fig.suptitle(title_with_mode(title or "Latent Energy Landscape of Proposed L-CEBM", demo_mode), y=0.98, fontsize=14)
        add_demo_watermark(fig, demo_mode)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    paths = save_figure(fig, output_dir, "latent_energy_landscape", config) if created_fig and output_dir else {}
    if created_fig:
        plt.close(fig)
    meta["paths"] = paths
    return meta
