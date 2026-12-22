"""Enhanced metrics for detailed evaluation and per-sample analysis."""

from __future__ import annotations

import numpy as np
import torch


def compute_fde_percentiles(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """Compute FDE distribution percentiles.

    Args:
        pred: [B, K, T, 2] predictions
        target: [B, T, 2] targets

    Returns:
        Dictionary with p25, p50, p75, p95, p99
    """
    # Get per-sample FDE (minFDE@K for each sample)
    pred_endpoints = pred[:, :, -1, :]  # [B, K, 2]
    target_endpoints = target[:, -1, :]  # [B, 2]
    fde_per_sample = torch.linalg.norm(pred_endpoints - target_endpoints[:, None, :], dim=-1).min(dim=1).values  # [B]
    fde_vals = fde_per_sample.detach().cpu().numpy()

    return {
        "fde_p25": float(np.percentile(fde_vals, 25)),
        "fde_p50": float(np.percentile(fde_vals, 50)),
        "fde_p75": float(np.percentile(fde_vals, 75)),
        "fde_p95": float(np.percentile(fde_vals, 95)),
        "fde_p99": float(np.percentile(fde_vals, 99)),
    }


def compute_ade_percentiles(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """Compute ADE distribution percentiles."""
    # Get per-sample ADE (minADE@K for each sample, averaged over timesteps)
    ade_per_timestep = torch.linalg.norm(pred - target[:, None], dim=-1)  # [B, K, T]
    ade_per_sample = ade_per_timestep.mean(dim=-1).min(dim=1).values  # [B] (minADE@K for each sample)
    ade_vals = ade_per_sample.detach().cpu().numpy()

    return {
        "ade_p25": float(np.percentile(ade_vals, 25)),
        "ade_p50": float(np.percentile(ade_vals, 50)),
        "ade_p75": float(np.percentile(ade_vals, 75)),
        "ade_p95": float(np.percentile(ade_vals, 95)),
        "ade_p99": float(np.percentile(ade_vals, 99)),
    }


def compute_success_rates(
    pred: torch.Tensor, target: torch.Tensor, thresholds: list[float] | None = None
) -> dict[str, float]:
    """Compute success rate (FDE < threshold) at multiple thresholds.

    Args:
        pred: [B, K, T, 2] predictions
        target: [B, T, 2] targets
        thresholds: List of FDE thresholds (default: [20, 50, 100, 200])

    Returns:
        Dictionary with success_rate_20m, success_rate_50m, etc.
    """
    if thresholds is None:
        thresholds = [20.0, 50.0, 100.0, 200.0]

    # Get per-sample FDE (minFDE@K for each sample)
    pred_endpoints = pred[:, :, -1, :]  # [B, K, 2]
    target_endpoints = target[:, -1, :]  # [B, 2]
    fde_values = torch.linalg.norm(pred_endpoints - target_endpoints[:, None, :], dim=-1).min(dim=1).values  # [B]

    results = {}

    for threshold in thresholds:
        success_rate = (fde_values <= threshold).float().mean().item()
        results[f"success_rate_{int(threshold)}m"] = float(success_rate)

    return results


def compute_prediction_uncertainty(pred: torch.Tensor) -> dict[str, float]:
    """Compute ensemble uncertainty metrics.

    Args:
        pred: [B, K, T, 2] predictions

    Returns:
        Dictionary with uncertainty statistics
    """
    # Compute variance across ensemble dimension
    ensemble_mean = pred.mean(dim=1)  # [B, T, 2]
    ensemble_var = pred.var(dim=1)  # [B, T, 2]
    ensemble_std = pred.std(dim=1)  # [B, T, 2]

    # Mean prediction std across time and batch
    mean_pred_std = ensemble_std.mean().item()

    # Std of ensemble_std (variability of prediction uncertainty)
    std_of_std = ensemble_std.std().item()

    # Mean variance
    mean_pred_var = ensemble_var.mean().item()

    # Endpoint uncertainty
    endpoint_std = ensemble_std[:, -1, :].mean().item()

    return {
        "mean_prediction_std": float(mean_pred_std),
        "std_of_prediction_std": float(std_of_std),
        "mean_prediction_variance": float(mean_pred_var),
        "endpoint_uncertainty_std": float(endpoint_std),
    }


def compute_calibration_analysis(
    pred: torch.Tensor,
    target: torch.Tensor,
    energy_pos: torch.Tensor | None = None,
    energy_neg: torch.Tensor | None = None,
    num_bins: int = 10,
) -> dict[str, float]:
    """Compute calibration metrics.

    Args:
        pred: [B, K, T, 2] predictions
        target: [B, T, 2] targets
        energy_pos: [B] positive energy scores (optional)
        energy_neg: [B, K] negative energy scores (optional)
        num_bins: Number of bins for calibration curve

    Returns:
        Dictionary with calibration metrics
    """
    # Get per-sample prediction errors (minFDE@K for each sample)
    pred_endpoints = pred[:, :, -1, :]  # [B, K, 2]
    target_endpoints = target[:, -1, :]  # [B, 2]
    fde_per_sample = torch.linalg.norm(pred_endpoints - target_endpoints[:, None, :], dim=-1).min(dim=1).values  # [B]
    fde_values = fde_per_sample.detach().cpu().numpy()  # [B]
    fde_values = np.atleast_1d(fde_values)  # Ensure at least 1D

    # Get ensemble uncertainty (std across K)
    ensemble_std = pred.std(dim=1)  # [B, T, 2]
    endpoint_std = ensemble_std[:, -1, :].norm(dim=-1).detach().cpu().numpy()  # [B]
    endpoint_std = np.atleast_1d(endpoint_std)  # Ensure at least 1D

    # Compute calibration error (MAE between std and error)
    calibration_error = float(np.mean(np.abs(fde_values - endpoint_std)))

    # Compute reliability curve
    sorted_indices = np.argsort(endpoint_std)
    sorted_errors = fde_values[sorted_indices]
    sorted_stds = endpoint_std[sorted_indices]

    # Bin the sorted data
    bin_size = len(sorted_indices) // num_bins
    bin_means_std = []
    bin_means_error = []

    for i in range(num_bins):
        start_idx = i * bin_size
        end_idx = (i + 1) * bin_size if i < num_bins - 1 else len(sorted_indices)
        if start_idx < len(sorted_indices):
            bin_means_std.append(np.mean(sorted_stds[start_idx:end_idx]))
            bin_means_error.append(np.mean(sorted_errors[start_idx:end_idx]))

    # Reliability AUC (approximate using bin means)
    if bin_means_std:
        bin_means_std = np.array(bin_means_std)
        bin_means_error = np.array(bin_means_error)
        reliability_auc = float(np.mean(np.abs(bin_means_std - bin_means_error)))
    else:
        reliability_auc = float('nan')

    results = {
        "calibration_error_mae": float(calibration_error),
        "reliability_auc": float(reliability_auc),
        "mean_prediction_error": float(np.mean(fde_values)),
        "mean_prediction_std": float(np.mean(endpoint_std)),
    }

    # Add energy calibration if available
    if energy_pos is not None and energy_neg is not None:
        energy_pos_np = energy_pos.detach().cpu().numpy()
        energy_neg_np = energy_neg.detach().cpu().numpy()

        # Compute energy gap
        energy_gap = float(energy_neg_np.mean() - energy_pos_np.mean())
        results["energy_gap"] = energy_gap

    return results


def compute_coverage_by_percentile(
    pred: torch.Tensor, target: torch.Tensor, percentiles: list[int] | None = None
) -> dict[str, float]:
    """Compute coverage at different percentiles of confidence.

    Args:
        pred: [B, K, T, 2] predictions
        target: [B, T, 2] targets
        percentiles: List of percentiles (default: [10, 20, ..., 90])

    Returns:
        Dictionary with coverage at each percentile
    """
    if percentiles is None:
        percentiles = list(range(10, 100, 10))

    # Get per-sample FDE (minFDE@K for each sample)
    pred_endpoints = pred[:, :, -1, :]  # [B, K, 2]
    target_endpoints = target[:, -1, :]  # [B, 2]
    fde_per_sample = torch.linalg.norm(pred_endpoints - target_endpoints[:, None, :], dim=-1).min(dim=1).values  # [B]
    fde_values = fde_per_sample.detach().cpu().numpy()  # [B]
    fde_values = np.atleast_1d(fde_values)

    # Get endpoint uncertainty
    ensemble_std = pred.std(dim=1)  # [B, T, 2]
    endpoint_std = ensemble_std[:, -1, :].norm(dim=-1).detach().cpu().numpy()  # [B]
    endpoint_std = np.atleast_1d(endpoint_std)

    results = {}
    for percentile in percentiles:
        threshold = np.percentile(endpoint_std, percentile)
        # Coverage: fraction of high-confidence samples (above percentile) where FDE is low
        mask = endpoint_std <= threshold
        if mask.sum() > 0:
            coverage = float((fde_values[mask] <= fde_values.mean()).mean())
        else:
            coverage = 0.0
        results[f"coverage_p{percentile}"] = coverage

    return results


def compute_per_sample_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    energy_pos: torch.Tensor | None = None,
    energy_neg: torch.Tensor | None = None,
) -> np.ndarray:
    """Compute per-sample metrics for detailed analysis.

    Args:
        pred: [B, K, T, 2] predictions
        target: [B, T, 2] targets
        energy_pos: [B] positive energy (optional)
        energy_neg: [B, K] negative energy (optional)

    Returns:
        Array of shape [B, num_metrics] with per-sample data
    """
    from src.metrics.trajectory_metrics import ade, fde, min_ade_k, min_fde_k

    batch_size = pred.shape[0]

    # Compute metrics for each sample
    ade_vals = ade(pred, target).detach().cpu().numpy()  # [B]
    fde_vals = fde(pred, target).detach().cpu().numpy()  # [B]
    min_ade_vals = min_ade_k(pred, target).detach().cpu().numpy()  # [B]
    min_fde_vals = min_fde_k(pred, target).detach().cpu().numpy()  # [B]

    # Ensemble uncertainty
    ensemble_std = pred.std(dim=1)  # [B, T, 2]
    endpoint_std = ensemble_std[:, -1, :].norm(dim=-1).detach().cpu().numpy()  # [B]

    # Stack metrics
    metrics_list = [ade_vals[:, None], fde_vals[:, None], min_ade_vals[:, None], min_fde_vals[:, None], endpoint_std[:, None]]

    # Add energy if available
    if energy_pos is not None:
        energy_pos_np = energy_pos.detach().cpu().numpy()[:, None]
        metrics_list.append(energy_pos_np)

    if energy_neg is not None:
        energy_neg_mean = energy_neg.detach().cpu().numpy().mean(axis=1, keepdims=True)
        metrics_list.append(energy_neg_mean)

    per_sample_metrics = np.concatenate(metrics_list, axis=1)
    return per_sample_metrics
