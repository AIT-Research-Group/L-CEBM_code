"""Uncertainty contour geometry figure."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .figure_style import (
    CONTOUR_STYLES,
    add_demo_watermark,
    add_start_marker,
    apply_figure_style,
    available_reason,
    case_series,
    compute_extent,
    cumulative_thresholds,
    density_from_points,
    deterministic_density,
    draw_context,
    draw_principal_axis,
    draw_unavailable_panel,
    extract_endpoints,
    final_start_point,
    prepare_axis,
    save_figure,
    subplot_label,
    title_with_mode,
)


def _gaussian_isotropic_density(points_xy: np.ndarray, grid_size: int, extent_km: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(points_xy, dtype=float) / 1000.0
    mean = points.mean(axis=0)
    spread = np.linalg.norm(points - mean[None, :], axis=1)
    sigma = max(float(spread.mean()), 0.2)
    x = np.linspace(extent_km[0], extent_km[1], grid_size)
    y = np.linspace(extent_km[2], extent_km[3], grid_size)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    density = np.exp(-((xx - mean[0]) ** 2 + (yy - mean[1]) ** 2) / (2 * sigma**2))
    density /= density.sum()
    return density.T, x, y


def _draw_density_contours(ax: plt.Axes, density: np.ndarray, xs: np.ndarray, ys: np.ndarray, levels: list[float]) -> dict[float, float]:
    thresholds = cumulative_thresholds(density, levels)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    for level in levels:
        linestyle, width = CONTOUR_STYLES[float(level)]
        ax.contour(xx, yy, density.T, levels=[thresholds[float(level)]], colors=["#1f1f1f"], linewidths=width, linestyles=[linestyle])
    return thresholds


def plot_uncertainty_contours(
    data: dict[str, Any],
    config: dict[str, Any],
    forecast_step: int = -1,
    case_id: int = 0,
    output_dir: str | None = None,
    axes: list[plt.Axes] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Render cumulative-probability contour geometry comparison."""
    apply_figure_style()
    grid_size = int(config.get("probability", {}).get("grid_size", 120))
    levels = [float(v) for v in config.get("probability", {}).get("contour_levels", [0.5, 0.8, 0.95])]
    created_fig = axes is None
    if created_fig:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharex=True, sharey=True)
    else:
        fig = axes[0].figure  # type: ignore[index]
    axes_arr = np.asarray(axes).ravel()
    extent = compute_extent(data, case_id, forecast_step=forecast_step, padding_km=1.2)
    start_xy = final_start_point(data, case_id)
    reference = case_series(data, "y_ref_opendrift", case_id)
    if reference is None:
        reference = case_series(data, "reference_trajectories", case_id)
    if reference is None:
        reference = case_series(data, "y_ref_mc", case_id)
    if reference is None:
        y_true = case_series(data, "y_true", case_id)
        reference_points = y_true[-1:, :] if y_true is not None else None
    else:
        reference_points = extract_endpoints(reference, forecast_step=forecast_step)
    original = case_series(data, "y_pred_original_cebm", case_id)
    lcebm = case_series(data, "y_pred_lcebm", case_id)
    meta: dict[str, Any] = {"extent_km": extent, "thresholds": {}}

    panels = [
        ("(a) Gaussian isotropic approximation", reference_points),
        ("(b) Original CEBM endpoint contour", extract_endpoints(original, forecast_step=forecast_step) if original is not None else None),
        ("(c) Proposed L-CEBM trajectory contour", extract_endpoints(lcebm, forecast_step=forecast_step) if lcebm is not None else None),
    ]
    for idx, (title, points) in enumerate(panels):
        ax = axes_arr[idx]
        subplot_label(ax, title.split(" ", 1)[0])
        prepare_axis(ax, title)
        draw_context(ax, data, extent)
        add_start_marker(ax, start_xy)
        if points is None or len(points) == 0:
            reason = "Reference samples unavailable" if idx == 0 else available_reason(data, "Endpoint-only CEBM" if idx == 1 else "Proposed L-CEBM")
            draw_unavailable_panel(ax, title, reason)
            continue
        if idx == 0:
            density, xs, ys = _gaussian_isotropic_density(points, grid_size, extent)
        elif len(points) == 1:
            density, xs, ys = deterministic_density(points[0], grid_size, extent)
        else:
            density, xs, ys = density_from_points(points, grid_size, extent)
        thresholds = _draw_density_contours(ax, density, xs, ys, levels)
        draw_principal_axis(ax, points)
        meta["thresholds"][title] = thresholds
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal", adjustable="box")

    if created_fig:
        legend_handles = [
            Line2D([0], [0], color="#1f1f1f", linewidth=2.0, linestyle=CONTOUR_STYLES[0.5][0], label="50%"),
            Line2D([0], [0], color="#1f1f1f", linewidth=2.0, linestyle=CONTOUR_STYLES[0.8][0], label="80%"),
            Line2D([0], [0], color="#1f1f1f", linewidth=2.0, linestyle=CONTOUR_STYLES[0.95][0], label="95%"),
        ]
        fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
        fig.suptitle(title_with_mode("Uncertainty Geometry and Cumulative Probability Contours", bool(data.get("demo_mode", False))), y=1.02, fontsize=14)
        add_demo_watermark(fig, bool(data.get("demo_mode", False)))
        fig.tight_layout(rect=(0, 0.05, 1, 0.96))

    paths = save_figure(fig, output_dir, "uncertainty_contours", config) if created_fig and output_dir else {}
    if created_fig:
        plt.close(fig)
    meta["paths"] = paths
    return meta
