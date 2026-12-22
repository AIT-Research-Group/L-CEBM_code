"""OpenDrift generation and conversion orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.data.opendrift_adapter import OpenDriftLeewayRunner
from src.data.opendrift_converter import convert_raw_directory_to_splits


def generate_opendrift_dataset(cfg: dict[str, Any], root: str | Path | None = None) -> dict[str, Path]:
    """Generate raw OpenDrift cases and convert them into train/val/test splits."""
    runner = OpenDriftLeewayRunner(cfg)
    runner.run_all_cases()
    converted_root = Path(root or cfg["opendrift"]["converted_dir"])
    return convert_raw_directory_to_splits(cfg["opendrift"]["output_dir"], cfg, converted_root)

