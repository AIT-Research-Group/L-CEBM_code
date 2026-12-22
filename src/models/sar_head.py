"""SAR search-region probability outputs and metrics."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.metrics.sar_metrics import containment_metrics


class SARSearchRegionHead(nn.Module):
    """Convert trajectory ensembles into probability grids and containment metrics."""

    def __init__(self, grid_size: int = 100, levels: list[float] | None = None) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.levels = levels or [0.5, 0.8, 0.95]

    @staticmethod
    def _thresholds(prob: np.ndarray, levels: list[float]) -> dict[str, float]:
        flat = np.sort(prob.ravel())[::-1]
        cdf = np.cumsum(flat)
        out = {}
        for level in levels:
            idx = min(int(np.searchsorted(cdf, level, side="left")), len(flat) - 1)
            out[str(level)] = float(flat[idx])
        return out

    def _single_probability_map(self, pts: np.ndarray) -> dict[str, np.ndarray | dict[str, float]]:
        pad = max(200.0, 0.1 * float(np.ptp(pts, axis=0).max() + 1.0))
        x_range = (float(pts[:, 0].min() - pad), float(pts[:, 0].max() + pad))
        y_range = (float(pts[:, 1].min() - pad), float(pts[:, 1].max() + pad))
        hist, xedges, yedges = np.histogram2d(pts[:, 0], pts[:, 1], bins=self.grid_size, range=[x_range, y_range])
        prob = hist / max(hist.sum(), 1.0)
        return {"probability": prob.T, "xedges": xedges, "yedges": yedges, "thresholds": self._thresholds(prob, self.levels)}

    def probability_map(self, trajectories: torch.Tensor) -> dict[str, np.ndarray | dict[str, float]]:
        """Estimate probability maps from final ensemble points.

        For batch size 1, return a single map for backwards compatibility.
        For larger batches, return stacked arrays plus per-example threshold metadata.
        """
        final = trajectories.detach().cpu().numpy()[:, :, -1, :]
        maps = [self._single_probability_map(final[i]) for i in range(final.shape[0])]
        if len(maps) == 1:
            return maps[0]
        return {
            "probability": np.stack([item["probability"] for item in maps], axis=0),
            "xedges": np.stack([item["xedges"] for item in maps], axis=0),
            "yedges": np.stack([item["yedges"] for item in maps], axis=0),
            "thresholds": [item["thresholds"] for item in maps],
            "batch": maps,
        }

    def metrics(self, trajectories: torch.Tensor, target: torch.Tensor | None = None) -> dict[str, float]:
        final = trajectories[:, :, -1, :]
        centered = final - final.mean(dim=1, keepdim=True)
        cov = torch.matmul(centered.transpose(1, 2), centered) / max(final.shape[1] - 1, 1)
        eye = torch.eye(2, device=final.device).expand(final.shape[0], -1, -1)
        eigvals, eigvecs = torch.linalg.eigh(cov + 1e-6 * eye)
        anisotropy = eigvals[:, -1] / eigvals[:, 0].clamp_min(1e-6)
        angles = torch.atan2(eigvecs[:, 1, -1], eigvecs[:, 0, -1])
        out = {
            "anisotropy_ratio": float(anisotropy.mean().detach().cpu()),
            "principal_direction": float(torch.atan2(torch.sin(angles).mean(), torch.cos(angles).mean()).detach().cpu()),
        }
        if target is not None:
            out.update(containment_metrics(trajectories, target, self.levels))
        return out

    def forward(self, trajectories: torch.Tensor, target: torch.Tensor | None = None) -> dict[str, object]:
        pmap = self.probability_map(trajectories)
        return {"probability_map": pmap, "metrics": self.metrics(trajectories, target)}
