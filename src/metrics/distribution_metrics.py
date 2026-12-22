"""Distributional forecast metrics."""

from __future__ import annotations

import torch


def _safe_cov(points: torch.Tensor) -> torch.Tensor:
    points = points.reshape(-1, points.shape[-1])
    eye = torch.eye(points.shape[-1], device=points.device)
    if points.shape[0] < 2:
        return 1e-6 * eye
    return torch.cov(points.T) + 1e-6 * eye


def energy_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    final = pred[:, :, -1, :]
    xy = torch.linalg.norm(final - target[:, None, -1, :], dim=-1).mean()
    xx = torch.cdist(final, final).mean()
    return 2 * xy - xx


def mmd_rbf(pred: torch.Tensor, target: torch.Tensor, sigma: float = 1000.0) -> torch.Tensor:
    x = pred[:, :, -1, :]
    y = target[:, None, -1, :]
    kxx = torch.exp(-torch.cdist(x, x).pow(2) / (2 * sigma**2)).mean()
    kxy = torch.exp(-torch.cdist(x, y).pow(2) / (2 * sigma**2)).mean()
    return kxx + 1.0 - 2 * kxy


def covariance_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    final = pred[:, :, -1, :].reshape(-1, 2)
    tgt = target[:, -1, :]
    cov_p = _safe_cov(final)
    cov_t = _safe_cov(tgt)
    return torch.linalg.norm(cov_p - cov_t)


def anisotropy_ratio_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    final = pred[:, :, -1, :].reshape(-1, 2)
    tgt = target[:, -1, :]
    vals_p = torch.linalg.eigvalsh(_safe_cov(final))
    vals_t = torch.linalg.eigvalsh(_safe_cov(tgt))
    return ((vals_p[-1] / vals_p[0].clamp_min(1e-6)) - (vals_t[-1] / vals_t[0].clamp_min(1e-6))).abs()


def principal_direction_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    def angle(points: torch.Tensor) -> torch.Tensor:
        _, vecs = torch.linalg.eigh(_safe_cov(points))
        return torch.atan2(vecs[1, -1], vecs[0, -1])

    return (angle(pred[:, :, -1, :].reshape(-1, 2)) - angle(target[:, -1, :])).abs()
