"""Utilities for carving out real-only OpenDrift evaluation subsets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _load_npz_payload(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    return {key: data[key] for key in data.files}


def _concat_payloads(payloads: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not payloads:
        raise ValueError("At least one payload is required.")
    keys = payloads[0].keys()
    merged: dict[str, np.ndarray] = {}
    for key in keys:
        merged[key] = np.concatenate([payload[key] for payload in payloads], axis=0)
    return merged


def _split_indices(num_cases: int, seed: int, val_count: int, test_count: int) -> dict[str, np.ndarray]:
    if num_cases <= 0:
        raise ValueError("num_cases must be positive.")
    if val_count <= 0 or test_count <= 0:
        raise ValueError("val_count and test_count must be positive.")
    if val_count + test_count >= num_cases:
        raise ValueError("val_count + test_count must leave at least one case for train.")
    rng = np.random.default_rng(seed)
    order = np.arange(num_cases)
    rng.shuffle(order)
    return {
        "val": order[:val_count],
        "test": order[val_count:val_count + test_count],
        "train": order[val_count + test_count:],
    }


def _select_rows(payload: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, np.ndarray]:
    selected: dict[str, np.ndarray] = {}
    for key, value in payload.items():
        selected[key] = value[indices]
    return selected


def _save_payload(payload: dict[str, np.ndarray], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


def _row_metadata(metadata_json: str) -> dict[str, Any]:
    try:
        return json.loads(str(metadata_json))
    except json.JSONDecodeError:
        return {}


def create_real_only_subset(
    source_root: str | Path,
    output_root: str | Path,
    *,
    seed: int = 42,
    val_count: int = 3,
    test_count: int = 4,
    require_time_coverage: bool = True,
) -> dict[str, Any]:
    """Create a real-only subset from a mixed OpenDrift-backed hybrid dataset."""
    source_root = Path(source_root)
    output_root = Path(output_root)
    split_payloads = []
    input_case_ids: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        split_path = source_root / f"{split}.npz"
        if not split_path.exists():
            raise FileNotFoundError(f"Missing source split: {split_path}")
        payload = _load_npz_payload(split_path)
        split_payloads.append(payload)
        input_case_ids[split] = {str(case_id) for case_id in payload["case_ids"]}
    merged = _concat_payloads(split_payloads)

    keep_indices = []
    skipped = []
    for index, raw_meta in enumerate(merged["metadata_json"]):
        meta = _row_metadata(str(raw_meta))
        is_real = str(meta.get("run_mode", "")).strip() == "real_opendrift"
        time_ok = bool(meta.get("time_coverage_ok", False))
        has_failure = bool(str(meta.get("failure_reason", "")).strip())
        if is_real and (time_ok or not require_time_coverage) and not has_failure:
            keep_indices.append(index)
        else:
            skipped.append(
                {
                    "case_id": str(merged["case_ids"][index]),
                    "run_mode": str(meta.get("run_mode", "unknown")),
                    "time_coverage_ok": bool(meta.get("time_coverage_ok", False)),
                    "failure_reason": str(meta.get("failure_reason", "")),
                }
            )
    if not keep_indices:
        raise RuntimeError("No real OpenDrift cases were found in the source dataset.")

    real_payload = _select_rows(merged, np.asarray(keep_indices, dtype=np.int64))
    splits = _split_indices(real_payload["x_past"].shape[0], seed, val_count, test_count)
    saved_paths = {}
    output_case_ids: dict[str, set[str]] = {}
    for split_name, split_idx in splits.items():
        split_payload = _select_rows(real_payload, split_idx)
        saved_paths[split_name] = str(_save_payload(split_payload, output_root / f"{split_name}.npz"))
        output_case_ids[split_name] = {str(case_id) for case_id in split_payload["case_ids"]}

    all_ref = real_payload["reference_trajectories"]
    spatial_extent = {
        "xmin_m": float(all_ref[..., 0].min()),
        "xmax_m": float(all_ref[..., 0].max()),
        "ymin_m": float(all_ref[..., 1].min()),
        "ymax_m": float(all_ref[..., 1].max()),
    }
    metadata = {
        "dataset_label": "OpenDrift real-only evaluation subset",
        "reference_label": "OpenDrift Reference",
        "source_root": str(source_root),
        "output_root": str(output_root),
        "source_case_counts": {name: len(ids) for name, ids in input_case_ids.items()},
        "num_source_cases": int(merged["x_past"].shape[0]),
        "num_real_cases": int(real_payload["x_past"].shape[0]),
        "num_skipped_cases": len(skipped),
        "skipped_cases": skipped,
        "split_sizes": {name: len(ids) for name, ids in output_case_ids.items()},
        "case_id_overlap": {
            "train_val": sorted(output_case_ids["train"] & output_case_ids["val"]),
            "train_test": sorted(output_case_ids["train"] & output_case_ids["test"]),
            "val_test": sorted(output_case_ids["val"] & output_case_ids["test"]),
        },
        "ensemble_size": int(real_payload["reference_trajectories"].shape[1]),
        "future_len": int(real_payload["reference_trajectories"].shape[2]),
        "past_len": int(real_payload["x_past"].shape[1]),
        "spatial_extent": spatial_extent,
        "seed": int(seed),
        "require_time_coverage": bool(require_time_coverage),
        "saved_paths": saved_paths,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
