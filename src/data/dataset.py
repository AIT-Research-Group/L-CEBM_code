"""PyTorch dataset helpers for SAR drift splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def _coerce_item(value: np.ndarray) -> torch.Tensor | str:
    """Convert numeric arrays to tensors while preserving string metadata."""
    if value.dtype.kind in {"U", "S"}:
        return str(value.item()) if value.ndim == 0 else str(value)
    if value.dtype.kind == "O":
        return str(value.item()) if value.ndim == 0 else str(value.tolist())
    return torch.from_numpy(value.astype(np.float32, copy=False))


class SyntheticSARDataset(Dataset):
    """Loads generated `.npz` split files and returns tensor dictionaries."""

    def __init__(self, root: str | Path, split: str) -> None:
        path = Path(root) / f"{split}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing split file: {path}")
        data = np.load(path, allow_pickle=False)
        self.items = {k: data[k] for k in data.files}

    def __len__(self) -> int:
        return int(self.items["x_past"].shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        return {k: _coerce_item(v[idx]) for k, v in self.items.items()}


def move_batch_to_device(batch: dict[str, torch.Tensor | str], device: torch.device) -> dict[str, torch.Tensor | str]:
    """Move a nested batch dictionary to a torch device."""
    moved: dict[str, torch.Tensor | str] = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved
