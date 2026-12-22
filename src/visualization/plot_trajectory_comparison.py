"""Trajectory-ensemble comparison figure."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .figure_style import (
    MODEL_COLORS,
    MODEL_TO_ARRAY_KEY,
    add_demo_watermark,
    add_start_marker,
    add_true_trajectory,
    apply_figure_style,
    available_reason,
    case_series,
    compute_extent,
    draw_context,
    draw_unavailable_panel,
    final_start_point,
    future_reference,
    model_order_from_config,
    prepare_axis,
    save_figure,
    subplot_label,
    title_with_mode,
    units_to_km,
)


def _plot_endpoint_only(ax: plt.Axes, sample: np.ndarray, start_xy: np.ndarray, color: str) -> None:
    endpoints = units_to_km(sample.reshape(-1, 2))
    start = units_to_km(start_xy.reshape(1, 2))[0]
    mean_endpoint = endpoints.mean(axis=0)
    ax.scatter(endpoints[:, 0], endpoints[:, 1], s=12, alpha=0.6, color=color, edgecolor="none")
    ax.plot([start[0], mean_endpoint[0]], [start[1], mean_endpoint[1]], linestyle="--", color=color, linewidth=1.8)
    ax.text(0.03, 0.06, "Endpoint-only", transform=ax.transAxes, fontsize=9, color=color, weight="bold")


def _plot_trajectory_samples(ax: plt.Axes, sample: np.ndarray, color: str, deterministic: bool = False) -> None:
    trajs = sample if sample.ndim == 3 else sample.reshape(1, *sample.shape)
    for idx, traj in enumerate(trajs):
        km = units_to_km(traj)
        alpha = 0.9 if deterministic else 0.18
        width = 2.2 if deterministic and idx == 0 else 1.05
        ax.plot(km[:, 0], km[:, 1], color=color, alpha=alpha, linewidth=width)


def plot_trajectory_comparison(
    data: dict[str, Any],
    config: dict[str, Any],
    case_id: int = 0,
    output_dir: str | None = None,
    axes: list[plt.Axes] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Render the 1x6 trajectory comparison figure."""
    apply_figure_style()
    order = model_order_from_config(config)
    panel_order = order[:6]
    created_fig = axes is None
    if created_fig:
        fig, axes = plt.subplots(1, 6, figsize=(24, 4.6), sharex=True, sharey=True)
    else:
        fig = axes[0].figure  # type: ignore[index]
    axes_arr = np.asarray(axes).ravel()
    extent = compute_extent(data, case_id, padding_km=1.4)
    start_xy = final_start_point(data, case_id)
    y_true = future_reference(data, case_id)
    panel_meta: dict[str, Any] = {"extent_km": extent, "models": {}}

    for index, model_name in enumerate(panel_order):
        ax = axes_arr[index]
        subplot_label(ax, f"({chr(97 + index)})")
        prepare_axis(ax, model_name)
        draw_context(ax, data, extent)
        add_start_marker(ax, start_xy)
        add_true_trajectory(ax, y_true, label="Reference trajectory")

        key = MODEL_TO_ARRAY_KEY.get(model_name)
        sample = case_series(data, key, case_id) if key is not None else None

        if model_name in {"OpenDrift Reference", "Monte Carlo Reference"}:
            sample = case_series(data, "y_ref_opendrift", case_id)
            if sample is None:
                sample = case_series(data, "reference_trajectories", case_id)
            if sample is None and model_name == "Monte Carlo Reference":
                sample = case_series(data, "y_ref_mc", case_id)
            if sample is None:
                if y_true is None:
                    draw_unavailable_panel(ax, model_name, available_reason(data, model_name))
                    continue
                ax.text(0.03, 0.06, "Reference only", transform=ax.transAxes, fontsize=9, color="#4f4f4f", weight="bold")
                panel_meta["models"][model_name] = {"available": True, "type": "reference_only"}
            else:
                _plot_trajectory_samples(ax, sample, MODEL_COLORS[model_name], deterministic=False)
                panel_meta["models"][model_name] = {"available": True, "num_samples": int(sample.shape[0])}
        elif sample is None:
            draw_unavailable_panel(ax, model_name, available_reason(data, model_name))
            panel_meta["models"][model_name] = {"available": False, "reason": available_reason(data, model_name)}
        elif model_name in {"Original CEBM", "Endpoint-only CEBM"}:
            _plot_endpoint_only(ax, sample, start_xy, MODEL_COLORS[model_name])
            panel_meta["models"][model_name] = {"available": True, "endpoint_only": True, "num_samples": int(sample.shape[0])}
        elif model_name in {"LSTM Deterministic", "Transformer Deterministic"}:
            _plot_trajectory_samples(ax, sample, MODEL_COLORS[model_name], deterministic=True)
            ax.text(0.03, 0.06, "Single trajectory", transform=ax.transAxes, fontsize=9, color=MODEL_COLORS[model_name], weight="bold")
            panel_meta["models"][model_name] = {"available": True, "deterministic": True}
        else:
            _plot_trajectory_samples(ax, sample, MODEL_COLORS[model_name], deterministic=False)
            panel_meta["models"][model_name] = {"available": True, "num_samples": int(sample.shape[0])}

        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal", adjustable="box")

    if created_fig:
        handles = [
            Line2D([0], [0], marker="*", color="w", markerfacecolor="#2ca02c", markeredgecolor="black", markersize=11, label="Start position"),
            Line2D([0], [0], color="black", linewidth=2.0, label="Reference trajectory"),
            Line2D([0], [0], color=MODEL_COLORS["Proposed L-CEBM"], linewidth=1.5, label="Predicted samples"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=MODEL_COLORS["Endpoint-only CEBM"], markersize=7, label="Endpoint cloud"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), frameon=False)
        fig.suptitle(title_with_mode("Trajectory Ensemble Comparison Across Forecasting Paradigms", bool(data.get("demo_mode", False))), y=1.02, fontsize=14)
        add_demo_watermark(fig, bool(data.get("demo_mode", False)))
        fig.tight_layout(rect=(0, 0.05, 1, 0.96))

    paths = save_figure(fig, output_dir, "trajectory_comparison", config) if created_fig and output_dir else {}
    if created_fig:
        plt.close(fig)
    panel_meta["paths"] = paths
    return panel_meta
