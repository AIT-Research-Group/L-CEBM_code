"""Trajectory and waypoint reconstruction losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def trajectory_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean MSE over all samples and times."""
    return F.mse_loss(pred, target[:, None].expand_as(pred))


def best_of_k_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Best-of-K trajectory MSE preserving multimodality."""
    per = ((pred - target[:, None]) ** 2).mean(dim=(-1, -2))
    return per.min(dim=1).values.mean()


def waypoint_targets(future: torch.Tensor, num_waypoints: int) -> torch.Tensor:
    """Select future positions at evenly spaced waypoint times."""
    idx = torch.linspace(0, future.shape[1] - 1, num_waypoints, device=future.device).round().long()
    return future[:, idx]


def waypoint_mse(pred_waypoints: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
    target = waypoint_targets(future, pred_waypoints.shape[2])
    per = ((pred_waypoints - target[:, None]) ** 2).mean(dim=(-1, -2))
    return per.min(dim=1).values.mean()

