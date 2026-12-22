"""WP1: build data/opendrift_v2 with real forcing and a deterministic leeway baseline.

Run from the project root:  python scripts/pa1_build_dataset.py
Uses the case split recorded in data/opendrift_v2/metadata.json (42/9/9).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.pa1_dataset_builder import build_pa1_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    arch = ROOT / "archive_v10/data_opendrift"
    if arch.exists():
        splits = {s: [str(c) for c in np.load(arch / f"{s}.npz")["case_ids"]] for s in ("train", "val", "test")}
    else:  # same split, recorded in the dataset metadata
        import json
        splits = json.loads((ROOT / "data/opendrift_v2/metadata.json").read_text())["splits"]
    summary = build_pa1_dataset(ROOT / "outputs/opendrift/raw_real_materialize", ROOT / "data/forcing", splits, ROOT / "data/opendrift_v2")
    print({k: len(v) for k, v in summary["splits"].items()})


if __name__ == "__main__":
    main()
