"""Probability heatmap comparison figure."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .figure_style import (
    MODEL_TO_ARRAY_KEY,
    add_demo_watermark,
    add_start_marker,
    apply_figure_style,
    available_reason,
    case_series,
    compute_extent,
    density_from_points,
    deterministic_density,
    draw_context,
    draw_unavailable_panel,
    extract_endpoints,
    final_start_point,
    model_order_from_config,
    prepare_axis,
    save_figure,
    subplot_label,
    title_with_mode,
)


def plot_probability_heatmaps(
    data: dict[str, Any],
    config: dict[str, Any],
    forecast_step: int = -1,
    case_id: int = 0,
    output_dir: str | None = None,
    axes: list[plt.Axes] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare forecast-horizon probability densities across models."""
    apply_figure_style()
    order = model_order_from_config(config)
    panel_order = order[:6]
    grid_size = int(config.get("probability", {}).get("grid_size", 120))
    created_fig = axes is None
    if created_fig:
        fig, axes = plt.subplots(1, 6, figsize=(24, 4.8), sharex=True, sharey=True)
    else:
        fig = axes[0].figure  # type: ignore[index]
    axes_arr = np.asarray(axes).ravel()
    extent = compute_extent(data, case_id, forecast_step=forecast_step, padding_km=1.2)
    start_xy = final_start_point(data, case_id)
    rendered: list[tuple[plt.Axes, str, np.ndarray, np.ndarray, np.ndarray] | tuple[plt.Axes, str, None, None, None]] = []
    meta: dict[str, Any] = {"extent_km": extent, "models": {}}
    global_max = 0.0

    for index, model_name in enumerate(panel_order):
        ax = axes_arr[index]
        subplot_label(ax, f"({chr(97 + index)})")
        prepare_axis(ax, model_name)
        draw_context(ax, data, extent)
        add_start_marker(ax, start_xy)

        if model_name in {"OpenDrift Reference", "Monte Carlo Reference"}:
            sample = case_series(data, "y_ref_opendrift", case_id)
            if sample is None:
                sample = case_series(data, "reference_trajectories", case_id)
            if sample is None and model_name == "Monte Carlo Reference":
                sample = case_series(data, "y_ref_mc", case_id)
        else:
            key = MODEL_TO_ARRAY_KEY.get(model_name)
            sample = case_series(data, key, case_id) if key else None

        if sample is None:
            draw_unavailable_panel(ax, model_name, available_reason(data, model_name))
            meta["models"][model_name] = {"available": False, "reason": available_reason(data, model_name)}
            rendered.append((ax, model_name, None, None, None))
            continue

        if model_name == "LSTM Deterministic":
            point = extract_endpoints(sample, forecast_step=forecast_step)[0]
            density, xs, ys = deterministic_density(point, grid_size, extent)
            ax.text(0.03, 0.06, "Deterministic approximation", transform=ax.transAxes, fontsize=9, color="#555555")
        else:
            endpoints = extract_endpoints(sample, forecast_step=forecast_step)
            density, xs, ys = density_from_points(endpoints.reshape(-1, 2), grid_size, extent, smooth=True)

        global_max = max(global_max, float(density.max()))
        rendered.append((ax, model_name, density, xs, ys))
        meta["models"][model_name] = {"available": True, "max_density": float(density.max())}
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal", adjustable="box")

    heatmaps: list[Any] = []
    for item in rendered:
        ax, model_name, density, _, _ = item
        if density is None:
            continue
        image = ax.imshow(
            density.T,
            origin="lower",
            extent=extent,
            cmap="viridis",
            aspect="auto",
            vmin=0.0,
            vmax=global_max if global_max > 0 else 1.0,
        )
        heatmaps.append(image)

    if created_fig:
        if heatmaps:
            cbar = fig.colorbar(heatmaps[-1], ax=axes_arr.tolist(), orientation="horizontal", fraction=0.05, pad=0.08)
            cbar.set_label("Probability density")
        fig.suptitle(title_with_mode("Forecast-Horizon Probability Heatmaps", bool(data.get("demo_mode", False))), y=1.02, fontsize=14)
        add_demo_watermark(fig, bool(data.get("demo_mode", False)))
        fig.subplots_adjust(left=0.04, right=0.995, top=0.87, bottom=0.16, wspace=0.12)

    paths = save_figure(fig, output_dir, "probability_heatmaps", config) if created_fig and output_dir else {}
    if created_fig:
        plt.close(fig)
    meta["paths"] = paths
    return meta
