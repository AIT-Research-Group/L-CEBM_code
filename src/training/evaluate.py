"""Evaluation loop and artifact export for result visualization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import move_batch_to_device
from src.losses.total_objective import TotalObjectiveLoss
from src.metrics.distribution_metrics import anisotropy_ratio_error, covariance_error, energy_distance, mmd_rbf, principal_direction_error
from src.metrics.sar_metrics import RuntimeMeter, containment_metrics
from src.metrics.trajectory_metrics import ade, fde, min_ade_k, min_fde_k
from src.training.enhanced_metrics import (
    compute_ade_percentiles,
    compute_calibration_analysis,
    compute_coverage_by_percentile,
    compute_fde_percentiles,
    compute_per_sample_metrics,
    compute_prediction_uncertainty,
    compute_success_rates,
)


def _model_registry(available_name: str | None, metrics: dict[str, float], reason: str = "not implemented or not evaluated") -> dict[str, dict[str, object]]:
    names = [
        "OpenDrift Reference",
        "Monte Carlo Reference",
        "Original CEBM",
        "Endpoint-only CEBM",
        "MDN",
        "CVAE",
        "LSTM Deterministic",
        "Transformer Deterministic",
        "Gaussian latent baseline",
        "Proposed L-CEBM",
    ]
    registry: dict[str, dict[str, object]] = {}
    for name in names:
        if name == available_name:
            registry[name] = {"available": True, **metrics}
        elif name == "Endpoint-only CEBM" and available_name == "Original CEBM":
            registry[name] = {"available": True, **metrics}
        else:
            registry[name] = {"available": False, "reason": reason}
    return registry


def infer_report_model_name(model: torch.nn.Module) -> str | None:
    variant = str(getattr(model, "variant", ""))
    if variant == "deterministic":
        return "LSTM Deterministic"
    if variant == "gaussian_latent":
        return "Gaussian latent baseline"
    if variant.startswith("lb_ebm"):
        return "Proposed L-CEBM"
    return None


def prediction_array_key(model_name: str | None) -> str | None:
    mapping = {
        "LSTM Deterministic": "y_pred_lstm",
        "Transformer Deterministic": "y_pred_transformer",
        "Gaussian latent baseline": "y_pred_gaussian_latent",
        "Proposed L-CEBM": "y_pred_lcebm",
    }
    return mapping.get(model_name)


def _reference_target(batch: dict[str, torch.Tensor | str]) -> torch.Tensor:
    if isinstance(batch.get("reference_trajectories"), torch.Tensor):
        return batch["reference_trajectories"].mean(dim=1)
    if isinstance(batch.get("x_future"), torch.Tensor):
        return batch["x_future"]
    raise ValueError("Batch does not contain a compatible future reference target.")


def _ensemble_reference(batch: dict[str, torch.Tensor | str]) -> torch.Tensor | None:
    reference = batch.get("reference_trajectories")
    return reference if isinstance(reference, torch.Tensor) else None


def _pairwise_ensemble_metrics(pred: torch.Tensor, reference: torch.Tensor) -> dict[str, torch.Tensor]:
    pred_final = pred[:, :, -1, :]
    ref_final = reference[:, :, -1, :]
    cross = torch.cdist(pred_final, ref_final)
    wasserstein = cross.min(dim=2).values.mean(dim=1).mean()
    pred_center = pred_final.mean(dim=1)
    ref_center = ref_final.mean(dim=1)
    center_gap = torch.linalg.norm(pred_center - ref_center, dim=-1).mean()
    pred_spread = torch.linalg.norm(pred_final - pred_center[:, None, :], dim=-1)
    ref_spread = torch.linalg.norm(ref_final - ref_center[:, None, :], dim=-1)
    radius_gap_p80 = (torch.quantile(pred_spread, 0.8, dim=1) - torch.quantile(ref_spread, 0.8, dim=1)).abs().mean()
    radius_gap_p95 = (torch.quantile(pred_spread, 0.95, dim=1) - torch.quantile(ref_spread, 0.95, dim=1)).abs().mean()

    def covariance(points: torch.Tensor) -> torch.Tensor:
        centered = points - points.mean(dim=1, keepdim=True)
        cov = torch.matmul(centered.transpose(1, 2), centered) / max(points.shape[1] - 1, 1)
        eye = torch.eye(2, device=points.device).unsqueeze(0)
        return cov + 1e-6 * eye

    pred_cov = covariance(pred_final)
    ref_cov = covariance(ref_final)
    covariance_err = torch.linalg.norm(pred_cov - ref_cov, dim=(1, 2)).mean()

    pred_vals, pred_vecs = torch.linalg.eigh(pred_cov)
    ref_vals, ref_vecs = torch.linalg.eigh(ref_cov)
    pred_ratio = pred_vals[:, -1] / pred_vals[:, 0].clamp_min(1e-6)
    ref_ratio = ref_vals[:, -1] / ref_vals[:, 0].clamp_min(1e-6)
    anisotropy_err = (pred_ratio - ref_ratio).abs().mean()
    pred_dir = torch.atan2(pred_vecs[:, 1, -1], pred_vecs[:, 0, -1])
    ref_dir = torch.atan2(ref_vecs[:, 1, -1], ref_vecs[:, 0, -1])
    principal_err = torch.atan2(torch.sin(pred_dir - ref_dir), torch.cos(pred_dir - ref_dir)).abs().mean()
    return {
        "Wasserstein": wasserstein,
        "center_gap": center_gap,
        "radius_gap_p80": radius_gap_p80,
        "radius_gap_p95": radius_gap_p95,
        "covariance_error": covariance_err,
        "anisotropy_ratio_error": anisotropy_err,
        "principal_direction_error": principal_err,
    }


def _kde_nll(pred: torch.Tensor, reference: torch.Tensor, bandwidth: float = 1000.0) -> torch.Tensor:
    pred_final = pred[:, :, -1, :]
    ref_final = reference[:, :, -1, :]
    sqdist = torch.cdist(ref_final, pred_final).pow(2)
    kernel = torch.exp(-sqdist / (2.0 * bandwidth**2))
    density = kernel.mean(dim=-1).clamp_min(1e-8)
    return (-torch.log(density)).mean()


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    levels: list[float],
    collect_artifacts: bool = False,
    pred_transform=None,
) -> dict[str, object]:
    """Evaluate model and optionally collect prediction arrays for result visualization."""
    model.eval()
    objective = TotalObjectiveLoss(getattr(model, "_cfg", {})).to(device)
    sums: dict[str, float] = {}
    n = 0
    runtime = 0.0
    samples = 0
    artifact_store: dict[str, list[np.ndarray]] = {
        "y_true": [],
        "x_past": [],
        "e_future": [],
        "reference_trajectories": [],
    }
    model_name = infer_report_model_name(model)
    pred_key = prediction_array_key(model_name)
    if pred_key is not None:
        artifact_store[pred_key] = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        meter = RuntimeMeter()
        out = model(batch)
        pred = out["trajectories"]
        if pred_transform is not None:
            pred = pred_transform(pred)
        runtime += meter.stop(pred.shape[0] * pred.shape[1])["runtime_per_forecast"]
        samples += pred.shape[0] * pred.shape[1]
        target = _reference_target(batch)
        reference_ensemble = _ensemble_reference(batch)
        _, objective_terms = objective(out, batch, model.ebm)
        e_pos = out["energy_pos"]
        e_neg = out["energy_neg"]
        energy_calib = (e_pos[:, None] < e_neg).float().mean()
        metrics = {
            "ADE": ade(pred, target),
            "FDE": fde(pred, target),
            "minADE@K": min_ade_k(pred, target),
            "minFDE@K": min_fde_k(pred, target),
            "EnergyDistance": energy_distance(pred, target),
            "MMD": mmd_rbf(pred, target),
            "covariance_error": covariance_error(pred, target),
            "anisotropy_ratio_error": anisotropy_ratio_error(pred, target),
            "principal_direction_error": principal_direction_error(pred, target),
            "mean_KL": torch.tensor(objective_terms["kl_mean"], device=device),
            "mean_positive_energy": torch.tensor(objective_terms["energy_pos_mean"], device=device),
            "mean_negative_energy": torch.tensor(objective_terms["energy_neg_mean"], device=device),
            "energy_gap": torch.tensor(objective_terms["energy_gap"], device=device),
            "plan_reconstruction_error": torch.tensor(objective_terms["loss_plan"], device=device),
            "prediction_reconstruction_error": torch.tensor(objective_terms["loss_pred_pos"], device=device),
            "best_of_k_trajectory_error": torch.tensor(objective_terms["loss_pred"], device=device),
            "energy_calibration_proxy": energy_calib,
        }
        if reference_ensemble is not None:
            metrics.update(_pairwise_ensemble_metrics(pred, reference_ensemble))
            metrics["KDE_NLL"] = _kde_nll(pred, reference_ensemble)
        sar_target = reference_ensemble if reference_ensemble is not None else target
        metrics.update({k: torch.tensor(v, device=device) for k, v in containment_metrics(pred, sar_target, levels).items()})
        b = target.shape[0]
        if collect_artifacts:
            artifact_store["y_true"].append(target.detach().cpu().numpy())
            artifact_store["x_past"].append(batch["x_past"][:, :, :2].detach().cpu().numpy())
            artifact_store["e_future"].append(batch["e_future"].detach().cpu().numpy())
            if reference_ensemble is not None:
                artifact_store["reference_trajectories"].append(reference_ensemble.detach().cpu().numpy())
            if pred_key is not None:
                artifact_store[pred_key].append(pred.detach().cpu().numpy())
        for k, v in metrics.items():
            val = float(v.detach().cpu()) if torch.is_tensor(v) else float(v)
            if val == val and abs(val) != float("inf"):
                sums[k] = sums.get(k, 0.0) + val * b
        n += b
    flat_report: dict[str, float] = {k: v / max(n, 1) for k, v in sums.items()}
    flat_report["inference_runtime"] = runtime / max(len(loader), 1)
    flat_report["samples_per_second"] = samples / max(runtime, 1e-9)

    # === Enhanced metrics (per-sample analysis) ===
    # Reconstruct full predictions and targets from evaluation
    if artifact_store.get("y_true") and pred_key and artifact_store.get(pred_key):
        y_true_full = torch.from_numpy(np.concatenate(artifact_store["y_true"], axis=0)).to(device)
        y_pred_full = torch.from_numpy(np.concatenate(artifact_store[pred_key], axis=0)).to(device)

        # FDE and ADE percentiles
        flat_report.update(compute_fde_percentiles(y_pred_full, y_true_full))
        flat_report.update(compute_ade_percentiles(y_pred_full, y_true_full))

        # Success rates
        flat_report.update(compute_success_rates(y_pred_full, y_true_full))

        # Prediction uncertainty
        flat_report.update(compute_prediction_uncertainty(y_pred_full))

        # Calibration analysis
        flat_report.update(compute_calibration_analysis(y_pred_full, y_true_full))

        # Coverage by percentile
        flat_report.update(compute_coverage_by_percentile(y_pred_full, y_true_full))
    standardized_metrics = {
        "ADE": flat_report.get("ADE"),
        "FDE": flat_report.get("FDE"),
        "minADE@K": flat_report.get("minADE@K"),
        "minFDE@K": flat_report.get("minFDE@K"),
        "KDE_NLL": flat_report.get("KDE_NLL"),
        "EnergyDistance": flat_report.get("EnergyDistance"),
        "MMD": flat_report.get("MMD"),
        "Wasserstein": flat_report.get("Wasserstein"),
        "covariance_error": flat_report.get("covariance_error"),
        "center_gap": flat_report.get("center_gap"),
        "radius_gap_p80": flat_report.get("radius_gap_p80"),
        "radius_gap_p95": flat_report.get("radius_gap_p95"),
        "anisotropy_ratio_error": flat_report.get("anisotropy_ratio_error"),
        "principal_direction_error": flat_report.get("principal_direction_error"),
        "POC@50": flat_report.get("containment_0.5"),
        "POC@80": flat_report.get("containment_0.8"),
        "POC@95": flat_report.get("containment_0.95"),
        "Area@50": flat_report.get("area_coverage_0.5"),
        "Area@80": flat_report.get("area_coverage_0.8"),
        "Area@95": flat_report.get("area_coverage_0.95"),
        "false_search_area_proxy": flat_report.get("false_search_area_proxy_0.8"),
        "Search-area_efficiency": flat_report.get("search_area_efficiency_0.8"),
        "Inference_Time": flat_report.get("inference_runtime"),
        "Samples_per_second": flat_report.get("samples_per_second"),
    }
    report: dict[str, object] = dict(flat_report)
    report["demo_mode"] = False
    report["models"] = _model_registry(model_name, standardized_metrics)
    if collect_artifacts:
        report["prediction_artifacts"] = {
            key: np.concatenate(chunks, axis=0) if chunks else None for key, chunks in artifact_store.items()
        }
        report["prediction_artifacts"]["available_model_name"] = model_name
        report["prediction_artifacts"]["prediction_key"] = pred_key
    return report


def save_report(report: dict[str, object], path: str | Path) -> None:
    serializable = {k: v for k, v in report.items() if k != "prediction_artifacts"}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def save_prediction_artifacts(report: dict[str, object], predictions_path: str | Path, reference_path: str | Path) -> None:
    """Persist evaluation-time prediction arrays for the visualization pipeline."""
    artifacts = dict(report.get("prediction_artifacts", {}))
    if not artifacts:
        return
    prediction_payload: dict[str, np.ndarray] = {}
    reference_payload: dict[str, np.ndarray] = {}

    y_true = artifacts.get("y_true")
    x_past = artifacts.get("x_past")
    if isinstance(y_true, np.ndarray):
        prediction_payload["y_true"] = y_true
        reference_payload["y_true"] = y_true
    reference_trajs = artifacts.get("reference_trajectories")
    if isinstance(reference_trajs, np.ndarray):
        prediction_payload["y_ref_opendrift"] = reference_trajs
        reference_payload["reference_trajectories"] = reference_trajs
    if isinstance(x_past, np.ndarray):
        prediction_payload["x_past"] = x_past
        reference_payload["x_past"] = x_past

    pred_key = artifacts.get("prediction_key")
    if isinstance(pred_key, str) and isinstance(artifacts.get(pred_key), np.ndarray):
        prediction_payload[pred_key] = artifacts[pred_key]

    Path(predictions_path).parent.mkdir(parents=True, exist_ok=True)
    Path(reference_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(predictions_path, **prediction_payload)
    np.savez_compressed(reference_path, **reference_payload)
