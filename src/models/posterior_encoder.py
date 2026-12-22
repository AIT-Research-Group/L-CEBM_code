"""Posterior encoder q_phi(z | P, X)."""

from __future__ import annotations

import torch
from torch import nn


class PosteriorEncoder(nn.Module):
    """Approximate posterior q_phi(z | P, X).

    Args:
        context_dim: hidden context dimension for X.
        num_waypoints: number of plan waypoints in P.
        latent_dim: latent belief dimension.
        hidden_dim: MLP hidden dimension.
        future_len: optional detailed trajectory length for Y summaries.
        use_future_trajectory_summary: concatenate flattened Y when provided.

    Inputs:
        h: `[B, hidden_dim]`
        waypoints: `[B, num_waypoints, 2]`
        future: optional `[B, future_len, 2]`

    Outputs:
        mu_z, logvar_z, z_pos: each `[B, latent_dim]`.
    """

    def __init__(
        self,
        context_dim: int,
        num_waypoints: int,
        latent_dim: int,
        hidden_dim: int,
        future_len: int | None = None,
        use_future_trajectory_summary: bool = True,
    ) -> None:
        super().__init__()
        self.num_waypoints = num_waypoints
        self.latent_dim = latent_dim
        self.use_future_trajectory_summary = use_future_trajectory_summary
        future_dim = (future_len or 0) * 2 if use_future_trajectory_summary else 0
        in_dim = context_dim + num_waypoints * 2 + future_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, h: torch.Tensor, waypoints: torch.Tensor, future: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert h.ndim == 2, "h must be [B,H]"
        assert waypoints.ndim == 3 and waypoints.shape[1:] == (self.num_waypoints, 2), "waypoints must be [B,W,2]"
        pieces = [h, waypoints.reshape(waypoints.shape[0], -1)]
        if self.use_future_trajectory_summary:
            if future is None:
                raise ValueError("future trajectory Y is required when use_future_trajectory_summary=True")
            assert future.ndim == 3 and future.shape[-1] == 2, "future must be [B,T,2]"
            pieces.append(future.reshape(future.shape[0], -1))
        features = torch.cat(pieces, dim=-1)
        hidden = self.net(features)
        mu = self.mu(hidden)
        logvar = self.logvar(hidden).clamp(-8.0, 6.0)
        eps = torch.randn_like(mu)
        z = mu + eps * torch.exp(0.5 * logvar)
        return mu, logvar, z

