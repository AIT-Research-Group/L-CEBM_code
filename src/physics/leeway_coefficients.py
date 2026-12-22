"""Leeway coefficient database loader.

Maps object-type indices (normalised 0..1 as used in object_meta[:,0]) to
per-type leeway multipliers from the project leeway_database.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch


class LeewayDatabase:
    """Load and query the leeway coefficient database.

    The JSON database stores entries with fields:
        id, name_en, multiplier (beta), modifier, divergence

    object_meta[:,0] is object_type_norm ∈ [0,1] — a linear encoding of the
    discrete object index.  This class converts that back to an integer index
    and returns the corresponding beta (wind-drift multiplier).

    Args:
        path: path to leeway_database.json
    """

    def __init__(self, path: str | Path) -> None:
        with open(path, "r", encoding="utf-8") as f:
            records = json.load(f)
        self.ids: list[str] = [r["id"] for r in records]
        self.betas: list[float] = [float(r["multiplier"]) for r in records]
        self.modifiers: list[float] = [float(r["modifier"]) for r in records]
        self.divergences: list[float] = [float(r["divergence"]) for r in records]
        self.n = len(records)

    def _norm_to_idx(self, object_type_norm: torch.Tensor) -> torch.Tensor:
        """Convert normalised float [0,1] → integer object index [0, n-1]."""
        idx = (object_type_norm * (self.n - 1)).round().long().clamp(0, self.n - 1)
        return idx

    def beta_for_batch(self, object_type_norm: torch.Tensor, device: torch.device | None = None) -> torch.Tensor:
        """Return beta (wind-leeway multiplier) tensor for a batch.

        Args:
            object_type_norm: [...] float tensor of normalised object type
            device: target device
        Returns:
            beta tensor of same shape [...]
        """
        idx = self._norm_to_idx(object_type_norm)
        beta_table = torch.tensor(self.betas, dtype=torch.float32)
        if device is not None:
            beta_table = beta_table.to(device)
        return beta_table[idx]

    def get_coefficients(self, object_id: str) -> dict[str, float]:
        """Return coefficients for a named object type."""
        if object_id not in self.ids:
            raise KeyError(f"Unknown object id: {object_id!r}. Available: {self.ids}")
        i = self.ids.index(object_id)
        return {"beta": self.betas[i], "modifier": self.modifiers[i], "divergence": self.divergences[i]}

    def __len__(self) -> int:
        return self.n

    def __repr__(self) -> str:
        return f"LeewayDatabase({self.n} types: {self.ids})"
