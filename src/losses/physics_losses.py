"""Physics consistency losses."""

from __future__ import annotations

import torch

from src.physics.drift_dynamics import compute_drift_velocity


def physics_consistency_loss(pred: torch.Tensor, e_future: torch.Tensor, object_meta: torch.Tensor, dt: float) -> torch.Tensor:
    """Compare predicted finite-difference velocity with physical drift velocity."""
    if pred.shape[-2] < 2:
        return pred.new_tensor(0.0)
    v_pred = torch.diff(pred, dim=2) / dt
    env = e_future[:, None, 1:, :].expand(-1, pred.shape[1], -1, -1)
    current, wind, stokes = env[..., 0:2], env[..., 2:4], env[..., 4:6]
    beta = object_meta[:, None, None, 1]
    buoyancy = object_meta[:, None, None, 2]
    alpha = 0.75 + 0.25 * buoyancy
    gamma = 0.2 + 0.15 * buoyancy
    v_phys = compute_drift_velocity(current, wind, stokes, alpha, beta, gamma)
    return (v_pred - v_phys).pow(2).mean()

