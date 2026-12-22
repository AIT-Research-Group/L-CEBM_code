"""Evaluation helpers for OpenDrift-based ensemble forecasts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.data_sources import build_dataset, ensure_dataset
from src.models.full_model import PhysicsGuidedTransformerLBEBM
from src.training.checkpointing import load_checkpoint
from src.training.evaluate import evaluate_model
from src.training.spread_audit import build_spread_audit, save_spread_audit
from src.utils.device import get_device


def _teacher_reference_metrics(dataset) -> dict[str, Any]:
    reference = dataset.items.get("reference_trajectories")
    if reference is None:
        return {"available": False, "reason": "reference_trajectories not present"}
    endpoints = reference[:, :, -1, :]
    spread = np.linalg.norm(endpoints - endpoints.mean(axis=1, keepdims=True), axis=-1)
    return {
        "available": True,
        "role": "teacher_reference",
        "mean_endpoint_spread": float(spread.mean()),
        "ensemble_size": int(reference.shape[1]),
    }


def _apply_spread_scale(pred: torch.Tensor, scale: float) -> torch.Tensor:
    mean_path = pred.mean(dim=1, keepdim=True)
    return mean_path + float(scale) * (pred - mean_path)


def _calibration_score(report: dict[str, Any], levels: list[float], level_weights: list[float], area_weight: float) -> float:
    score = 0.0
    for level, weight in zip(levels, level_weights):
        score += float(weight) * float(report.get(f"containment_{level}", 0.0))
    score -= float(area_weight) * float(report.get("area_coverage_0.95", 0.0))
    return score


def _fit_posthoc_spread_scale(model, cfg: dict[str, Any], device: torch.device) -> dict[str, Any] | None:
    calibration_cfg = cfg.get("evaluation", {}).get("posthoc_spread_calibration", {})
    if not calibration_cfg or not calibration_cfg.get("enabled", False):
        return None
    val_dataset = build_dataset(cfg, "val")
    val_loader = DataLoader(val_dataset, batch_size=cfg["training"]["batch_size"], shuffle=False)
    levels = [float(v) for v in calibration_cfg.get("levels", [0.8, 0.95])]
    level_weights = [float(v) for v in calibration_cfg.get("level_weights", [1.0] * len(levels))]
    if len(level_weights) != len(levels):
        raise ValueError("evaluation.posthoc_spread_calibration.level_weights must match levels length")
    scales = [float(v) for v in calibration_cfg.get("candidate_scales", [1.0, 1.5, 2.0, 2.5, 3.0])]
    area_weight = float(calibration_cfg.get("area_weight", 0.0))
    best: dict[str, Any] | None = None
    for scale in scales:
        report = evaluate_model(
            model,
            val_loader,
            device,
            cfg["evaluation"]["contour_levels"],
            collect_artifacts=False,
            pred_transform=lambda pred, s=scale: _apply_spread_scale(pred, s),
        )
        score = _calibration_score(report, levels, level_weights, area_weight)
        candidate = {
            "scale": scale,
            "score": score,
            "POC@80": report.get("containment_0.8"),
            "POC@95": report.get("containment_0.95"),
            "Area@80": report.get("area_coverage_0.8"),
            "Area@95": report.get("area_coverage_0.95"),
        }
        if best is None or score > float(best["score"]):
            best = candidate
    return best


def evaluate_with_opendrift(cfg: dict[str, Any], checkpoint: str | Path) -> dict[str, Any]:
    """Evaluate the trained model against OpenDrift reference ensembles."""
    ensure_dataset(cfg)
    device = get_device(cfg.get("device", "auto"))
    model = PhysicsGuidedTransformerLBEBM(cfg).to(device)
    load_checkpoint(checkpoint, model, device)
    calibration = _fit_posthoc_spread_scale(model, cfg, device)
    dataset = build_dataset(cfg, "test")
    loader = DataLoader(dataset, batch_size=cfg["training"]["batch_size"], shuffle=False)
    pred_transform = None
    if calibration is not None:
        pred_transform = lambda pred, s=float(calibration["scale"]): _apply_spread_scale(pred, s)
    report = evaluate_model(
        model,
        loader,
        device,
        cfg["evaluation"]["contour_levels"],
        collect_artifacts=True,
        pred_transform=pred_transform,
    )
    reference_metrics = _teacher_reference_metrics(dataset)
    models = dict(report.get("models", {}))
    models["OpenDrift Reference"] = reference_metrics
    models.setdefault("Transformer Deterministic", {"available": False, "reason": "not implemented or not evaluated"})
    report["models"] = models
    if calibration is not None:
        report["posthoc_spread_calibration"] = calibration
    out_dir = Path(cfg.get("outputs", {}).get("root", "outputs/opendrift"))
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = report.get("prediction_artifacts", {})
    pred_key = artifacts.get("prediction_key")
    if isinstance(pred_key, str) and isinstance(artifacts.get(pred_key), np.ndarray) and isinstance(artifacts.get("reference_trajectories"), np.ndarray):
        audit = build_spread_audit(artifacts[pred_key], artifacts["reference_trajectories"])
        report["spread_audit"] = audit
        save_spread_audit(audit, out_dir)
    (out_dir / "evaluation_report.json").write_text(
        json.dumps({k: v for k, v in report.items() if k != "prediction_artifacts"}, indent=2),
        encoding="utf-8",
    )
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_dir / "predicted_trajectories.npz", **{k: v for k, v in artifacts.items() if isinstance(v, np.ndarray)})
    np.savez_compressed(
        pred_dir / "reference_trajectories.npz",
        **{
            "y_true": artifacts.get("y_true"),
            "x_past": artifacts.get("x_past"),
            "reference_trajectories": artifacts.get("reference_trajectories"),
        },
    )
    return report
