"""Calibration losses and approximations."""

from __future__ import annotations

import torch


def coverage_loss(pred: torch.Tensor, target: torch.Tensor, level: float = 0.8) -> torch.Tensor:
    """Approximate coverage mismatch using ensemble final-distance quantile."""
    d = torch.linalg.norm(pred[:, :, -1, :] - target[:, None, -1, :], dim=-1)
    r = torch.quantile(d.detach(), level, dim=1, keepdim=True)
    coverage = (d <= r).float().mean()
    return (coverage - level).abs()

