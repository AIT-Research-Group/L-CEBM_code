"""Device selection."""

from __future__ import annotations

import torch


def get_device(name: str = "auto") -> torch.device:
    """Return CUDA when available and requested by `auto`, else CPU."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)

