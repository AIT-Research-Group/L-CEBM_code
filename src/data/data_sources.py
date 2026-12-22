"""Dataset source routing for synthetic and UI-simulation generators."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from src.data.ensemble_dataset import EnsembleTrajectoryDataset
from src.data.opendrift_dataset import generate_opendrift_dataset
from src.data.synthetic_generator import ensure_dataset as ensure_synthetic_dataset
from src.data.synthetic_generator import generate_dataset as generate_synthetic_dataset
from src.data.dataset import SyntheticSARDataset
from src.data.ui_simulation_generator import generate_ui_simulation_dataset


def _dataset_source(cfg: dict[str, Any]) -> str:
    return str(cfg.get("data", {}).get("source", "synthetic")).strip().lower()


def generate_dataset(cfg: dict[str, Any], root: str | Path | None = None) -> None:
    """Generate train/val/test splits using the configured data source."""
    source = _dataset_source(cfg)
    generator: Callable[[dict[str, Any], str | Path | None], None]
    if source == "synthetic":
        generator = generate_synthetic_dataset
    elif source == "ui_simulation":
        generator = generate_ui_simulation_dataset
    elif source == "opendrift":
        generator = generate_opendrift_dataset
    else:
        raise ValueError(f"Unsupported data.source '{source}'. Expected 'synthetic', 'ui_simulation', or 'opendrift'.")
    generator(cfg, root=root)


def ensure_dataset(cfg: dict[str, Any], root: str | Path | None = None) -> None:
    """Generate splits only when one of train/val/test is missing."""
    root_path = Path(root or cfg["data"]["root"])
    required = [
        Path(cfg["data"].get(f"{name}_file", root_path / f"{name}.npz"))
        for name in ("train", "val", "test")
    ]
    if all(path.exists() for path in required):
        return
    generate_dataset(cfg, root=root_path)


def build_dataset(cfg: dict[str, Any], split: str):
    """Build the appropriate dataset class for the configured source."""
    source = _dataset_source(cfg)
    root_path = Path(cfg["data"]["root"])
    split_path = Path(cfg["data"].get(f"{split}_file", root_path / f"{split}.npz"))
    if source == "opendrift":
        return EnsembleTrajectoryDataset(split_path, mode=str(cfg["data"].get("mode", "ensemble")), seed=int(cfg.get("seed", 42)))
    return SyntheticSARDataset(split_path.parent, split_path.stem)
