"""Distribution-level ensemble losses for OpenDrift teacher training."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _flatten_trajectories(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(tensor.shape[0], tensor.shape[1], -1)


def best_of_k_trajectory_loss(predicted: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Match each predicted sample to the closest teacher trajectory."""
    diff = predicted[:, :, None] - reference[:, None]
    per_pair = diff.pow(2).mean(dim=(-1, -2))
    best_pred_to_ref = per_pair.min(dim=2).values.mean(dim=1)
    best_ref_to_pred = per_pair.min(dim=1).values.mean(dim=1)
    return 0.5 * (best_pred_to_ref + best_ref_to_pred).mean()


def energy_distance_loss(predicted: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    pred_flat = _flatten_trajectories(predicted)
    ref_flat = _flatten_trajectories(reference)
    cross = torch.cdist(pred_flat, ref_flat).mean(dim=(1, 2))
    pred_self = torch.cdist(pred_flat, pred_flat).mean(dim=(1, 2))
    ref_self = torch.cdist(ref_flat, ref_flat).mean(dim=(1, 2))
    return (2.0 * cross - pred_self - ref_self).mean()


def mmd_trajectory_loss(predicted: torch.Tensor, reference: torch.Tensor, sigma: float = 1500.0) -> torch.Tensor:
    pred_flat = _flatten_trajectories(predicted)
    ref_flat = _flatten_trajectories(reference)
    kxx = torch.exp(-torch.cdist(pred_flat, pred_flat).pow(2) / (2.0 * sigma**2)).mean(dim=(1, 2))
    kyy = torch.exp(-torch.cdist(ref_flat, ref_flat).pow(2) / (2.0 * sigma**2)).mean(dim=(1, 2))
    kxy = torch.exp(-torch.cdist(pred_flat, ref_flat).pow(2) / (2.0 * sigma**2)).mean(dim=(1, 2))
    return (kxx + kyy - 2.0 * kxy).mean()


def _soft_histogram(points: torch.Tensor, centers_x: torch.Tensor, centers_y: torch.Tensor, bandwidth: float | torch.Tensor) -> torch.Tensor:
    dx = points[:, None, None, 0] - centers_x[None, :, None]
    dy = points[:, None, None, 1] - centers_y[None, None, :]
    weights = torch.exp(-(dx.pow(2) + dy.pow(2)) / (2.0 * bandwidth**2))
    density = weights.sum(dim=0)
    return density / density.sum().clamp_min(1e-6)


def density_histogram_loss(predicted: torch.Tensor, reference: torch.Tensor, grid_size: int = 24) -> torch.Tensor:
    """Differentiate a smoothed density mismatch at mid and final horizons."""
    device = predicted.device
    time_indices = sorted(set([predicted.shape[2] // 2, predicted.shape[2] - 1]))
    loss = predicted.new_tensor(0.0)
    for time_index in time_indices:
        pred_points = predicted[:, :, time_index, :].reshape(predicted.shape[0], -1, 2)
        ref_points = reference[:, :, time_index, :].reshape(reference.shape[0], -1, 2)
        mins = torch.minimum(pred_points.amin(dim=1), ref_points.amin(dim=1))
        maxs = torch.maximum(pred_points.amax(dim=1), ref_points.amax(dim=1))
        spans = (maxs - mins).clamp_min(1.0)
        for batch_index in range(predicted.shape[0]):
            xs = torch.linspace(mins[batch_index, 0], maxs[batch_index, 0], grid_size, device=device)
            ys = torch.linspace(mins[batch_index, 1], maxs[batch_index, 1], grid_size, device=device)
            bandwidth = torch.max(spans[batch_index]).detach() / max(grid_size, 1) * 1.8 + 1e-6  # 0-d tensor, stays on device
            pred_density = _soft_histogram(pred_points[batch_index], xs, ys, bandwidth)
            ref_density = _soft_histogram(ref_points[batch_index], xs, ys, bandwidth)
            loss = loss + (pred_density - ref_density).pow(2).mean()
    return loss / max(predicted.shape[0] * len(time_indices), 1)


def _final_endpoints(trajectories: torch.Tensor) -> torch.Tensor:
    return trajectories[:, :, -1, :]


def _time_indices(num_steps: int, fractions: list[float] | tuple[float, ...] | None = None) -> list[int]:
    levels = list(fractions) if fractions is not None else [1.0]
    indices: list[int] = []
    for frac in levels:
        idx = int(round(float(frac) * max(num_steps - 1, 0)))
        idx = max(0, min(num_steps - 1, idx))
        if idx not in indices:
            indices.append(idx)
    return indices or [num_steps - 1]


def _contour_center_and_spread(final_positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    center = final_positions.mean(dim=1)
    spread = torch.linalg.norm(final_positions - center[:, None, :], dim=-1)
    return center, spread


def _soft_containment_score(radius: torch.Tensor, distances: torch.Tensor, softness: torch.Tensor) -> torch.Tensor:
    logits = (radius[:, None] - distances) / softness[:, None].clamp_min(1e-6)
    return torch.sigmoid(logits).mean(dim=1)


def final_mean_alignment_loss(predicted: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Directly align the predicted final search-region center with the teacher ensemble mean."""
    pred_final = _final_endpoints(predicted)
    ref_final = _final_endpoints(reference)
    pred_center = pred_final.mean(dim=1)
    ref_center = ref_final.mean(dim=1)
    ref_spread = torch.linalg.norm(ref_final - ref_center[:, None, :], dim=-1)
    scale = torch.quantile(ref_spread, 0.8, dim=1).clamp_min(1.0)
    return (torch.linalg.norm(pred_center - ref_center, dim=-1) / scale).mean()


def teacher_endpoint_occupancy_loss(
    predicted: torch.Tensor,
    reference: torch.Tensor,
    bandwidth_ratio: float = 0.35,
    min_bandwidth: float = 250.0,
) -> torch.Tensor:
    """Encourage teacher endpoints to fall inside regions covered by predicted endpoint samples."""
    pred_final = _final_endpoints(predicted)
    ref_final = _final_endpoints(reference)
    ref_center = ref_final.mean(dim=1)
    ref_spread = torch.linalg.norm(ref_final - ref_center[:, None, :], dim=-1)
    bandwidth = (torch.quantile(ref_spread, 0.8, dim=1) * bandwidth_ratio).clamp_min(min_bandwidth)
    sqdist = torch.cdist(ref_final, pred_final).pow(2)
    kernel = torch.exp(-sqdist / (2.0 * bandwidth[:, None, None].pow(2)))
    density = kernel.mean(dim=-1).clamp_min(1e-8)
    return (-torch.log(density)).mean()


def soft_poc_barrier_terms(
    predicted: torch.Tensor,
    reference: torch.Tensor,
    contour_levels: list[float] | tuple[float, ...] = (0.8, 0.95),
    soft_temperature_ratio: float = 0.35,
    level_margin: float = 0.02,
    level_weights: list[float] | tuple[float, ...] | None = None,
    time_fractions: list[float] | tuple[float, ...] | None = None,
    time_weights: list[float] | tuple[float, ...] | None = None,
) -> dict[str, torch.Tensor]:
    """Directly optimize a soft containment proxy aligned with POC evaluation."""
    horizon_indices = _time_indices(predicted.shape[2], time_fractions)
    t_weights = list(time_weights) if time_weights is not None else [1.0] * len(horizon_indices)
    if len(t_weights) != len(horizon_indices):
        raise ValueError("time_weights must match the resolved horizon indices length.")
    weights = list(level_weights) if level_weights is not None else [1.0] * len(contour_levels)
    if len(weights) != len(contour_levels):
        raise ValueError("level_weights must match contour_levels length.")

    barrier_loss = predicted.new_tensor(0.0)
    mean_soft_poc = predicted.new_tensor(0.0)
    time_total_weight = max(sum(float(w) for w in t_weights), 1e-6)
    level_total_weight = max(sum(float(w) for w in weights), 1e-6)

    for time_idx, time_weight in zip(horizon_indices, t_weights):
        tw = float(time_weight)
        pred_slice = predicted[:, :, time_idx, :]
        ref_slice = reference[:, :, time_idx, :]
        pred_center, pred_spread = _contour_center_and_spread(pred_slice)
        ref_center, ref_spread = _contour_center_and_spread(ref_slice)
        reference_scale = torch.quantile(ref_spread, 0.8, dim=1).clamp_min(1.0)
        softness = soft_temperature_ratio * reference_scale + 1e-6
        ref_distance_to_pred = torch.linalg.norm(ref_slice - pred_center[:, None, :], dim=-1)

        for level, level_weight in zip(contour_levels, weights):
            lw = float(level_weight)
            pred_radius = torch.quantile(pred_spread, float(level), dim=1)
            soft_poc = _soft_containment_score(pred_radius, ref_distance_to_pred, softness)
            target = min(float(level) + float(level_margin), 0.999)
            ratio = (soft_poc / target).clamp_max(1.0)
            barrier = -torch.log(ratio.clamp_min(1e-6))
            barrier_loss = barrier_loss + tw * lw * barrier.mean()
            mean_soft_poc = mean_soft_poc + tw * lw * soft_poc.mean()

    barrier_loss = barrier_loss / (time_total_weight * level_total_weight)
    mean_soft_poc = mean_soft_poc / (time_total_weight * level_total_weight)
    return {
        "total": barrier_loss,
        "soft_poc_mean": mean_soft_poc,
    }


def teacher_cover_radius_terms(
    predicted: torch.Tensor,
    reference: torch.Tensor,
    contour_levels: list[float] | tuple[float, ...] = (0.8, 0.95),
    level_weights: list[float] | tuple[float, ...] | None = None,
    time_fractions: list[float] | tuple[float, ...] | None = None,
    time_weights: list[float] | tuple[float, ...] | None = None,
    slack_ratio: float = 0.02,
    oversize_weight: float = 0.1,
) -> dict[str, torch.Tensor]:
    """Force predicted contour radii to cover teacher endpoints around the predicted center."""
    horizon_indices = _time_indices(predicted.shape[2], time_fractions)
    t_weights = list(time_weights) if time_weights is not None else [1.0] * len(horizon_indices)
    if len(t_weights) != len(horizon_indices):
        raise ValueError("time_weights must match the resolved horizon indices length.")
    weights = list(level_weights) if level_weights is not None else [1.0] * len(contour_levels)
    if len(weights) != len(contour_levels):
        raise ValueError("level_weights must match contour_levels length.")

    under_loss = predicted.new_tensor(0.0)
    over_loss = predicted.new_tensor(0.0)
    ratio_gap = predicted.new_tensor(0.0)
    time_total_weight = max(sum(float(w) for w in t_weights), 1e-6)
    level_total_weight = max(sum(float(w) for w in weights), 1e-6)

    for time_idx, time_weight in zip(horizon_indices, t_weights):
        tw = float(time_weight)
        pred_slice = predicted[:, :, time_idx, :]
        ref_slice = reference[:, :, time_idx, :]
        pred_center, pred_spread = _contour_center_and_spread(pred_slice)
        ref_center, ref_spread = _contour_center_and_spread(ref_slice)
        reference_scale = torch.quantile(ref_spread, 0.8, dim=1).clamp_min(1.0)
        teacher_distance_to_pred = torch.linalg.norm(ref_slice - pred_center[:, None, :], dim=-1)

        for level, level_weight in zip(contour_levels, weights):
            lw = float(level_weight)
            pred_radius = torch.quantile(pred_spread, float(level), dim=1)
            teacher_cover_radius = torch.quantile(teacher_distance_to_pred, float(level), dim=1)
            slack = slack_ratio * reference_scale
            under_gap = F.relu(teacher_cover_radius - pred_radius - slack)
            over_gap = F.relu(pred_radius - teacher_cover_radius - slack)
            under_loss = under_loss + tw * lw * (under_gap / reference_scale).mean()
            over_loss = over_loss + tw * lw * (over_gap / reference_scale).mean()
            ratio_gap = ratio_gap + tw * lw * ((teacher_cover_radius / pred_radius.clamp_min(1.0)).mean())

    under_loss = under_loss / (time_total_weight * level_total_weight)
    over_loss = over_loss / (time_total_weight * level_total_weight)
    ratio_gap = ratio_gap / (time_total_weight * level_total_weight)
    total = under_loss + oversize_weight * over_loss
    return {
        "total": total,
        "under": under_loss,
        "over": over_loss,
        "teacher_to_pred_radius_ratio": ratio_gap,
    }


def endpoint_geometry_matching_terms(
    predicted: torch.Tensor,
    reference: torch.Tensor,
    radius_levels: list[float] | tuple[float, ...] = (0.5, 0.8, 0.95),
) -> dict[str, torch.Tensor]:
    """Match final endpoint center, spread quantiles, covariance, and anisotropy geometry."""
    pred_final = _final_endpoints(predicted)
    ref_final = _final_endpoints(reference)
    pred_center, pred_spread = _contour_center_and_spread(pred_final)
    ref_center, ref_spread = _contour_center_and_spread(ref_final)
    scale = torch.quantile(ref_spread, 0.8, dim=1).clamp_min(1.0)

    center = (torch.linalg.norm(pred_center - ref_center, dim=-1) / scale).mean()

    radius = predicted.new_tensor(0.0)
    for level in radius_levels:
        pred_radius = torch.quantile(pred_spread, float(level), dim=1)
        ref_radius = torch.quantile(ref_spread, float(level), dim=1)
        radius = radius + ((pred_radius - ref_radius).abs() / scale).mean()
    radius = radius / max(len(radius_levels), 1)

    pred_cov = pred_final - pred_center[:, None, :]
    ref_cov = ref_final - ref_center[:, None, :]
    pred_cov = torch.matmul(pred_cov.transpose(1, 2), pred_cov) / max(pred_final.shape[1] - 1, 1)
    ref_cov = torch.matmul(ref_cov.transpose(1, 2), ref_cov) / max(ref_final.shape[1] - 1, 1)
    eye = torch.eye(pred_cov.shape[-1], device=pred_cov.device).unsqueeze(0)
    pred_cov = pred_cov + 1e-6 * eye
    ref_cov = ref_cov + 1e-6 * eye
    covariance = (torch.linalg.norm(pred_cov - ref_cov, dim=(1, 2)) / scale.pow(2)).mean()
    pred_vals, pred_vecs = torch.linalg.eigh(pred_cov)
    ref_vals, ref_vecs = torch.linalg.eigh(ref_cov)
    pred_ratio = pred_vals[:, -1] / pred_vals[:, 0].clamp_min(1e-6)
    ref_ratio = ref_vals[:, -1] / ref_vals[:, 0].clamp_min(1e-6)
    anisotropy = ((pred_ratio - ref_ratio).abs() / ref_ratio.clamp_min(1.0)).mean()

    pred_dir = torch.atan2(pred_vecs[:, 1, -1], pred_vecs[:, 0, -1])
    ref_dir = torch.atan2(ref_vecs[:, 1, -1], ref_vecs[:, 0, -1])
    direction = torch.atan2(torch.sin(pred_dir - ref_dir), torch.cos(pred_dir - ref_dir)).abs().mean()

    total = center + radius + covariance + 0.5 * anisotropy + 0.5 * direction
    return {
        "total": total,
        "center": center,
        "radius": radius,
        "covariance": covariance,
        "anisotropy": anisotropy,
        "direction": direction,
    }


def sar_calibration_terms(
    predicted: torch.Tensor,
    reference: torch.Tensor,
    contour_levels: list[float] | tuple[float, ...] = (0.5, 0.8, 0.95),
    soft_temperature_ratio: float = 0.35,
    center_weight: float = 1.0,
    radius_weight: float = 0.75,
    containment_weight: float = 2.0,
    level_weights: list[float] | tuple[float, ...] | None = None,
    undercoverage_weight: float = 1.0,
    overcoverage_weight: float = 0.5,
    time_fractions: list[float] | tuple[float, ...] | None = None,
    time_weights: list[float] | tuple[float, ...] | None = None,
) -> dict[str, torch.Tensor]:
    """Differentiable SAR contour matching focused on POC-oriented behavior."""
    horizon_indices = _time_indices(predicted.shape[2], time_fractions)
    t_weights = list(time_weights) if time_weights is not None else [1.0] * len(horizon_indices)
    if len(t_weights) != len(horizon_indices):
        raise ValueError("time_weights must match the resolved horizon indices length.")
    time_total_weight = max(sum(float(w) for w in t_weights), 1e-6)

    center_loss = predicted.new_tensor(0.0)
    radius_loss = predicted.new_tensor(0.0)
    containment_loss = predicted.new_tensor(0.0)
    weights = list(level_weights) if level_weights is not None else [1.0] * len(contour_levels)
    if len(weights) != len(contour_levels):
        raise ValueError("level_weights must match contour_levels length.")
    level_total_weight = max(sum(float(w) for w in weights), 1e-6)
    for time_idx, time_weight in zip(horizon_indices, t_weights):
        tw = float(time_weight)
        pred_slice = predicted[:, :, time_idx, :]
        ref_slice = reference[:, :, time_idx, :]
        pred_center, pred_spread = _contour_center_and_spread(pred_slice)
        ref_center, ref_spread = _contour_center_and_spread(ref_slice)
        reference_scale = torch.quantile(ref_spread, 0.8, dim=1).clamp_min(1.0)

        center_loss = center_loss + tw * (torch.linalg.norm(pred_center - ref_center, dim=-1) / reference_scale).mean()
        for level, level_weight in zip(contour_levels, weights):
            lw = float(level_weight)
            pred_radius = torch.quantile(pred_spread, float(level), dim=1)
            ref_radius = torch.quantile(ref_spread, float(level), dim=1)
            radius_loss = radius_loss + tw * lw * ((pred_radius - ref_radius).abs() / reference_scale).mean()

            ref_distance_to_pred = torch.linalg.norm(ref_slice - pred_center[:, None, :], dim=-1)
            softness = soft_temperature_ratio * reference_scale + 1e-6
            soft_containment = _soft_containment_score(pred_radius, ref_distance_to_pred, softness)
            under = F.relu(float(level) - soft_containment)
            over = F.relu(soft_containment - float(level))
            containment_loss = containment_loss + tw * lw * (
                undercoverage_weight * under.pow(2) + overcoverage_weight * over.pow(2)
            ).mean()

    center_loss = center_loss / time_total_weight
    radius_loss = radius_loss / (time_total_weight * level_total_weight)
    containment_loss = containment_loss / (time_total_weight * level_total_weight)
    total = center_weight * center_loss + radius_weight * radius_loss + containment_weight * containment_loss
    return {
        "total": total,
        "center": center_loss,
        "radius": radius_loss,
        "containment": containment_loss,
    }


def sar_calibration_loss(
    predicted: torch.Tensor,
    reference: torch.Tensor,
    contour_levels: list[float] | tuple[float, ...] = (0.5, 0.8, 0.95),
    soft_temperature_ratio: float = 0.35,
    center_weight: float = 1.0,
    radius_weight: float = 0.75,
    containment_weight: float = 2.0,
) -> torch.Tensor:
    terms = sar_calibration_terms(
        predicted,
        reference,
        contour_levels=contour_levels,
        soft_temperature_ratio=soft_temperature_ratio,
        center_weight=center_weight,
        radius_weight=radius_weight,
        containment_weight=containment_weight,
    )
    return terms["total"]


def search_area_regularization(
    predicted: torch.Tensor,
    reference: torch.Tensor,
    target_level: float = 0.8,
    soft_temperature_ratio: float = 0.35,
    oversize_margin: float = 1.1,
) -> torch.Tensor:
    pred_final = _final_endpoints(predicted)
    ref_final = _final_endpoints(reference)
    pred_center, pred_spread = _contour_center_and_spread(pred_final)
    ref_center, ref_spread = _contour_center_and_spread(ref_final)
    pred_radius = torch.quantile(pred_spread, target_level, dim=1)
    ref_radius = torch.quantile(ref_spread, target_level, dim=1).clamp_min(1.0)
    reference_scale = ref_radius

    ref_distance_to_pred = torch.linalg.norm(ref_final - pred_center[:, None, :], dim=-1)
    soft_contains = _soft_containment_score(pred_radius, ref_distance_to_pred, soft_temperature_ratio * reference_scale + 1e-6)
    undercoverage_penalty = F.relu(float(target_level) - soft_contains)

    area_ratio = pred_radius.pow(2) / ref_radius.pow(2)
    oversize_penalty = F.relu(area_ratio - oversize_margin)
    center_offset = torch.linalg.norm(pred_center - ref_center, dim=-1) / reference_scale
    return (undercoverage_penalty + 0.1 * oversize_penalty + 0.2 * center_offset).mean()
