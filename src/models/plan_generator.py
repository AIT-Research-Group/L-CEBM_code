"""Sparse future waypoint generator."""

from __future__ import annotations

import torch
from torch import nn


class PlanGenerator(nn.Module):
    """Generate coarse waypoints from context and latent beliefs."""

    def __init__(self, context_dim: int, latent_dim: int, hidden_dim: int, num_waypoints: int) -> None:
        super().__init__()
        self.num_waypoints = num_waypoints
        self.net = nn.Sequential(
            nn.Linear(context_dim + latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_waypoints * 2),
        )

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        h_exp = h.unsqueeze(1).expand(-1, z.shape[1], -1)
        out = self.net(torch.cat([h_exp, z], dim=-1))
        return out.view(z.shape[0], z.shape[1], self.num_waypoints, 2)

