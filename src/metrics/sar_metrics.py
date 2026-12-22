"""SAR-oriented metrics."""

from __future__ import annotations

import time

import torch


def _ensemble_region_radius(pred: torch.Tensor, level: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-example ensemble center and radius for a target containment level."""
    final = pred[:, :, -1]
    center = final.mean(dim=1)
    spread = torch.linalg.norm(final - center[:, None, :], dim=-1)
    radius = torch.quantile(spread, level, dim=1)
    return center, radius


def containment_metrics(pred: torch.Tensor, target: torch.Tensor, levels: list[float]) -> dict[str, float]:
    """Compute SAR containment against either one target path or a teacher ensemble.

    `target` may be:
    - [B, T, 2] single reference trajectories
    - [B, M, T, 2] reference ensembles
    """
    if target.ndim == 4:
        target_final = target[:, :, -1]
        target_is_ensemble = True
    else:
        target_final = target[:, -1]
        target_is_ensemble = False
    out = {}
    for level in levels:
        center, radius = _ensemble_region_radius(pred, level)
        if target_is_ensemble:
            target_distance = torch.linalg.norm(target_final - center[:, None, :], dim=-1)
            contains_target = target_distance <= radius[:, None]
            containment_value = contains_target.float().mean()
        else:
            target_distance = torch.linalg.norm(target_final - center, dim=-1)
            contains_target = target_distance <= radius
            containment_value = contains_target.float().mean()
        area = torch.pi * radius.pow(2)
        out[f"containment_{level}"] = float(containment_value.detach().cpu())
        out[f"area_coverage_{level}"] = float(area.mean().detach().cpu())
        out[f"search_area_efficiency_{level}"] = float((1.0 / (area + 1e-6)).mean().detach().cpu())
        out[f"false_search_area_proxy_{level}"] = float((~contains_target).float().mean().detach().cpu())
    return out


class RuntimeMeter:
    """Small runtime helper for inference metrics."""

    def __init__(self) -> None:
        self.start = time.perf_counter()

    def stop(self, num_samples: int) -> dict[str, float]:
        elapsed = time.perf_counter() - self.start
        return {"runtime_per_forecast": elapsed, "samples_per_second": num_samples / max(elapsed, 1e-9)}
