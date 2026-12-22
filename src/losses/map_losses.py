"""Map feasibility losses."""

from __future__ import annotations

import torch

from src.physics.constraints import coastline_mask_penalty, speed_feasibility_penalty


def map_feasibility_loss(pred: torch.Tensor, dt: float) -> torch.Tensor:
    """Combine land mask and speed feasibility penalties."""
    return coastline_mask_penalty(pred) + 0.1 * speed_feasibility_penalty(pred, dt)

