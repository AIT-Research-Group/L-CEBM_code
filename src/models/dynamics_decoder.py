"""Dynamics-aware trajectory decoder."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from src.physics.drift_dynamics import physics_baseline_future

if TYPE_CHECKING:
    from src.physics.leeway_coefficients import LeewayDatabase


class DynamicsAwareDecoder(nn.Module):
    """Decode future trajectories as residuals over a physics baseline."""

    def __init__(
        self,
        context_dim: int,
        latent_dim: int,
        env_dim: int,
        hidden_dim: int,
        future_len: int,
        dt: float,
        residual_step_scale: float = 0.02,
        use_rk4: bool = False,
        leeway_db: "LeewayDatabase | None" = None,
    ) -> None:
        super().__init__()
        self.future_len = future_len
        self.dt = dt
        self.residual_step_scale = float(residual_step_scale)
        self.use_rk4 = use_rk4
        self.leeway_db = leeway_db
        self.env_proj = nn.Linear(env_dim, hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(context_dim + latent_dim + hidden_dim + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def _waypoint_interp(self, waypoints: torch.Tensor, future_len: int) -> torch.Tensor:
        """Linearly assign each future step to an interpolated sparse waypoint."""
        b, k, w, _ = waypoints.shape
        idx = torch.linspace(0, w - 1, future_len, device=waypoints.device)
        lo = idx.floor().long()
        hi = idx.ceil().long().clamp_max(w - 1)
        frac = (idx - lo.float()).view(1, 1, future_len, 1)
        return (1 - frac) * waypoints[:, :, lo] + frac * waypoints[:, :, hi]

    def forward(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        waypoints: torch.Tensor,
        e_future: torch.Tensor,
        x_last: torch.Tensor,
        object_meta: torch.Tensor,
        variant: str = "lb_ebm_full",
        baseline_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # PA1: the physical baseline s^L_t is precomputed in the dataset (closed-loop leeway
        # integration from real forcing, see src/data/pa1_dataset_builder.py) and passed in.
        if baseline_override is not None:
            baseline = baseline_override
        else:
            baseline = physics_baseline_future(x_last, e_future, object_meta, self.dt, use_rk4=self.use_rk4, leeway_db=self.leeway_db)
        if variant == "physics_baseline":
            return baseline.unsqueeze(1).expand(-1, z.shape[1], -1, -1), baseline
        b, k, _, _ = waypoints.shape
        wp = self._waypoint_interp(waypoints, e_future.shape[1])
        env = self.env_proj(e_future).unsqueeze(1).expand(-1, k, -1, -1)
        h_exp = h[:, None, None, :].expand(-1, k, e_future.shape[1], -1)
        z_exp = z[:, :, None, :].expand(-1, -1, e_future.shape[1], -1)
        residual_step = self.net(torch.cat([h_exp, z_exp, env, wp], dim=-1))
        residual = torch.cumsum(self.residual_step_scale * residual_step, dim=2)
        return baseline.unsqueeze(1) + residual, baseline
