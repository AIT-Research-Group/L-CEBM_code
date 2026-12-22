"""Differentiable geospatial and physical constraints."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def signed_distance_to_valid_region(points: torch.Tensor, coast_x: float = -2500.0) -> torch.Tensor:
    """Positive distance is valid water; negative is land."""
    return points[..., 0] - coast_x


def coastline_mask_penalty(points: torch.Tensor, coast_x: float = -2500.0, margin: float = 100.0) -> torch.Tensor:
    """Penalty for points on or close to a synthetic land half-plane."""
    sdf = signed_distance_to_valid_region(points, coast_x)
    return F.relu(margin - sdf).mean()


def speed_feasibility_penalty(traj: torch.Tensor, dt: float, max_speed: float = 3.0) -> torch.Tensor:
    """Penalize unrealistically high step speeds."""
    if traj.shape[-2] < 2:
        return traj.new_tensor(0.0)
    speed = torch.linalg.norm(torch.diff(traj, dim=-2), dim=-1) / dt
    return F.relu(speed - max_speed).pow(2).mean()


def no_land_crossing_penalty(traj: torch.Tensor, coast_x: float = -2500.0) -> torch.Tensor:
    """Simple land-crossing penalty using all predicted points."""
    return coastline_mask_penalty(traj, coast_x=coast_x, margin=0.0)

