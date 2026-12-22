"""Checkpoint helpers."""

from __future__ import annotations

from pathlib import Path

import torch


def save_checkpoint(path: str | Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer | None, cfg: dict, extra: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict() if optimizer else None, "cfg": cfg, "extra": extra or {}}, path)


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    map_location: str | torch.device = "cpu",
    strict: bool = False,
) -> dict:
    ckpt = torch.load(path, map_location=map_location)
    missing_keys, unexpected_keys = model.load_state_dict(ckpt["model"], strict=strict)
    ckpt["missing_keys"] = list(missing_keys)
    ckpt["unexpected_keys"] = list(unexpected_keys)
    return ckpt
