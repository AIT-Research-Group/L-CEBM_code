"""Preprocessing helpers for future real-data integrations."""

from __future__ import annotations

import torch


def standardize(x: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return standardized tensor, mean, and std along batch/time axes."""
    dims = tuple(range(x.ndim - 1))
    mean = x.mean(dim=dims, keepdim=True)
    std = x.std(dim=dims, keepdim=True).clamp_min(eps)
    return (x - mean) / std, mean, std

