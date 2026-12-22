"""Trajectory forecast metrics."""

from __future__ import annotations

import torch


def ade(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.linalg.norm(pred - target[:, None], dim=-1).mean()


def fde(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.linalg.norm(pred[:, :, -1] - target[:, None, -1], dim=-1).mean()


def min_ade_k(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.linalg.norm(pred - target[:, None], dim=-1).mean(dim=-1).min(dim=1).values.mean()


def min_fde_k(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.linalg.norm(pred[:, :, -1] - target[:, None, -1], dim=-1).min(dim=1).values.mean()


def waypoint_error(waypoints: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
    idx = torch.linspace(0, future.shape[1] - 1, waypoints.shape[2], device=future.device).round().long()
    return torch.linalg.norm(waypoints - future[:, None, idx], dim=-1).mean()


def crps_score(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Energy-form Continuous Ranked Probability Score (CRPS) at each timestep.

    CRPS = E[||pred - target||] - 0.5 * E[||pred_i - pred_j||]

    Lower is better; equals zero for a perfect deterministic forecast.

    Args:
        pred: [B, K, T, 2] ensemble trajectories
        target: [B, T, 2] ground truth
    Returns:
        scalar mean CRPS
    """
    # E[||pred - target||]  [B, T]
    acc = torch.linalg.norm(pred - target[:, None], dim=-1).mean(dim=1)
    # E[||pred_i - pred_j||]  — sample pairwise spread  [B, T]
    # Use random subsample trick for efficiency (K*(K-1) pairs → K pairs)
    k = pred.shape[1]
    idx_a = torch.randperm(k, device=pred.device)
    idx_b = torch.roll(idx_a, 1)
    spread = torch.linalg.norm(pred[:, idx_a] - pred[:, idx_b], dim=-1).mean(dim=1)
    return (acc - 0.5 * spread).mean()


def coverage_at_level(pred: torch.Tensor, target: torch.Tensor, level: float = 0.80) -> torch.Tensor:
    """Fraction of ground-truth endpoints covered by the `level` quantile radius.

    Args:
        pred: [B, K, T, 2] ensemble trajectories (uses final timestep)
        target: [B, T, 2] ground truth (uses final timestep)
        level: quantile level, e.g. 0.80 for 80% radius
    Returns:
        coverage fraction ∈ [0, 1]
    """
    pred_end = pred[:, :, -1, :]        # [B, K, 2]
    target_end = target[:, -1, :]       # [B, 2]
    center = pred_end.mean(dim=1)       # [B, 2]
    radii = torch.linalg.norm(pred_end - center[:, None, :], dim=-1)  # [B, K]
    threshold = torch.quantile(radii, level, dim=1)                    # [B]
    dist_to_center = torch.linalg.norm(target_end - center, dim=-1)   # [B]
    return (dist_to_center <= threshold).float().mean()

