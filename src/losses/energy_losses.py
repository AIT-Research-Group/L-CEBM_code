"""Energy-based contrastive losses."""

from __future__ import annotations

import torch
from torch import nn


class PositiveLatentEncoder(nn.Module):
    """Project ground-truth residual summary into a positive latent belief."""

    def __init__(self, future_len: int, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(future_len * 2, 64), nn.SiLU(), nn.Linear(64, latent_dim))

    def forward(self, future: torch.Tensor, baseline: torch.Tensor) -> torch.Tensor:
        residual = (future - baseline).reshape(future.shape[0], -1)
        return self.net(residual)


def contrastive_energy_loss(pos_energy: torch.Tensor, neg_energy: torch.Tensor, reg_weight: float = 1e-3) -> torch.Tensor:
    """Lower positive energies and raise negative energies with mild L2 regularization."""
    return pos_energy.mean() - neg_energy.mean() + reg_weight * (pos_energy.pow(2).mean() + neg_energy.pow(2).mean())

