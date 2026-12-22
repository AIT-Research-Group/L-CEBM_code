"""Dataset class for ensemble-level reference trajectories."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.dataset import _coerce_item


class EnsembleTrajectoryDataset(Dataset):
    """Load ensemble trajectory cases and expose configurable compatibility modes."""

    def __init__(self, path: str | Path, mode: str = "ensemble", seed: int = 42) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Missing ensemble dataset split: {self.path}")
        self.mode = str(mode or "ensemble")
        self.rng = np.random.default_rng(seed)
        data = np.load(self.path, allow_pickle=False)
        self.items = {k: data[k] for k in data.files}
        self._length = int(self.items["x_past"].shape[0])

    def __len__(self) -> int:
        return self._length

    def _reference_selection(self, idx: int) -> np.ndarray:
        reference = np.asarray(self.items["reference_trajectories"][idx], dtype=np.float32)
        if self.mode == "sample_one":
            sample_index = int(self.rng.integers(0, reference.shape[0]))
            return reference[sample_index]
        return reference.mean(axis=0).astype(np.float32)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = {k: _coerce_item(v[idx]) for k, v in self.items.items()}
        reference = torch.as_tensor(self.items["reference_trajectories"][idx], dtype=torch.float32)
        endpoints = torch.as_tensor(self.items["reference_endpoints"][idx], dtype=torch.float32)
        waypoints = torch.as_tensor(self.items["reference_waypoints"][idx], dtype=torch.float32)

        if self.mode == "endpoint":
            x_future = reference.mean(dim=0)
        elif self.mode == "sample_one":
            sample_index = int(self.rng.integers(0, reference.shape[0]))
            x_future = reference[sample_index]
        else:
            x_future = reference.mean(dim=0)

        item.update(
            {
                "reference_trajectories": reference,
                "reference_endpoints": endpoints,
                "reference_waypoints": waypoints,
                "start_position": torch.as_tensor(self.items["start_positions"][idx], dtype=torch.float32),
                "case_id": str(self.items["case_ids"][idx]),
                "x_future": x_future,
                "p_future": waypoints.mean(dim=0),
            }
        )
        return item

