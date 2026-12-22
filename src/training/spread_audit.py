"""Spread-collapse diagnostics for SAR ensemble evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _quantile(values: np.ndarray, level: float, axis: int = 1) -> np.ndarray:
    return np.quantile(values, float(level), axis=axis)


def build_spread_audit(predicted: np.ndarray, reference: np.ndarray, levels: list[float] | tuple[float, ...] = (0.5, 0.8, 0.95)) -> dict[str, Any]:
    pred_final = predicted[:, :, -1, :]
    ref_final = reference[:, :, -1, :]

    pred_center = pred_final.mean(axis=1)
    ref_center = ref_final.mean(axis=1)
    pred_spread = np.linalg.norm(pred_final - pred_center[:, None, :], axis=-1)
    ref_spread = np.linalg.norm(ref_final - ref_center[:, None, :], axis=-1)
    teacher_distance_to_pred = np.linalg.norm(ref_final - pred_center[:, None, :], axis=-1)

    summary: dict[str, Any] = {
        "num_cases": int(predicted.shape[0]),
        "ensemble_size_pred": int(predicted.shape[1]),
        "ensemble_size_ref": int(reference.shape[1]),
        "center_gap_mean": float(np.linalg.norm(pred_center - ref_center, axis=-1).mean()),
        "center_gap_median": float(np.median(np.linalg.norm(pred_center - ref_center, axis=-1))),
        "levels": {},
    }
    for level in levels:
        pred_radius = _quantile(pred_spread, level)
        ref_radius = _quantile(ref_spread, level)
        teacher_cover_radius = _quantile(teacher_distance_to_pred, level)
        ratio = teacher_cover_radius / np.clip(pred_radius, 1e-6, None)
        summary["levels"][str(level)] = {
            "pred_radius_mean": float(pred_radius.mean()),
            "pred_radius_median": float(np.median(pred_radius)),
            "reference_radius_mean": float(ref_radius.mean()),
            "teacher_cover_radius_mean": float(teacher_cover_radius.mean()),
            "teacher_to_pred_radius_ratio_mean": float(ratio.mean()),
            "teacher_to_pred_radius_ratio_median": float(np.median(ratio)),
            "teacher_to_pred_radius_ratio_max": float(ratio.max()),
        }
    return summary


def save_spread_audit(audit: dict[str, Any], output_dir: str | Path) -> None:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "spread_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    lines = [
        "# Spread Audit",
        "",
        f"- num_cases: {audit['num_cases']}",
        f"- ensemble_size_pred: {audit['ensemble_size_pred']}",
        f"- ensemble_size_ref: {audit['ensemble_size_ref']}",
        f"- center_gap_mean: {audit['center_gap_mean']}",
        f"- center_gap_median: {audit['center_gap_median']}",
    ]
    for level, values in audit.get("levels", {}).items():
        lines.append(f"- level {level}:")
        lines.append(f"  pred_radius_mean={values['pred_radius_mean']}")
        lines.append(f"  reference_radius_mean={values['reference_radius_mean']}")
        lines.append(f"  teacher_cover_radius_mean={values['teacher_cover_radius_mean']}")
        lines.append(f"  teacher_to_pred_radius_ratio_mean={values['teacher_to_pred_radius_ratio_mean']}")
        lines.append(f"  teacher_to_pred_radius_ratio_max={values['teacher_to_pred_radius_ratio_max']}")
    (out_dir / "spread_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
