"""SAR-oriented search region figure."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .figure_style import (
    CONTOUR_STYLES,
    MODEL_TO_ARRAY_KEY,
    add_demo_watermark,
    add_scalebar,
    add_start_marker,
    apply_figure_style,
    case_series,
    compute_extent,
    containment_for_density,
    contour_area_km2,
    cumulative_thresholds,
    density_from_points,
    draw_context,
    extract_endpoints,
    final_start_point,
    future_reference,
    prepare_axis,
    save_figure,
    subplot_label,
    title_with_mode,
)


def plot_sar_search_area(
    data: dict[str, Any],
    config: dict[str, Any],
    model: str = "Proposed L-CEBM",
    forecast_step: int = -1,
    case_id: int = 0,
    output_dir: str | None = None,
    ax: plt.Axes | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Visualize density-driven SAR search contours."""
    apply_figure_style()
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(7.2, 6.0))
    else:
        fig = ax.figure
    assert ax is not None
    extent = compute_extent(data, case_id, forecast_step=forecast_step, padding_km=1.25)
    start_xy = final_start_point(data, case_id)
    sample = case_series(data, MODEL_TO_ARRAY_KEY[model], case_id)
    if sample is None:
        ax.axis("off")
        ax.text(0.5, 0.5, "Proposed L-CEBM predictions unavailable", ha="center", va="center", fontsize=11, weight="bold")
        paths = save_figure(fig, output_dir, "sar_search_area", config) if created_fig and output_dir else {}
        if created_fig:
            plt.close(fig)
        return {"paths": paths, "available": False}
    grid_size = int(config.get("probability", {}).get("grid_size", 120))
    levels = [float(v) for v in config.get("probability", {}).get("contour_levels", [0.5, 0.8, 0.95])]
    endpoints = extract_endpoints(sample, forecast_step=forecast_step)
    density, xs, ys = density_from_points(endpoints.reshape(-1, 2), grid_size, extent)
    thresholds = cumulative_thresholds(density, levels)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    prepare_axis(ax, title or "SAR Search-Region Contours")
    subplot_label(ax, "(f)")
    draw_context(ax, data, extent)
    add_start_marker(ax, start_xy)
    image = ax.imshow(density.T, origin="lower", extent=extent, cmap="viridis", alpha=0.95, aspect="auto")
    contour_meta: dict[str, Any] = {}
    for level in levels:
        linestyle, width = CONTOUR_STYLES[level]
        ax.contour(xx, yy, density.T, levels=[thresholds[level]], colors=["#f3f3f3"], linewidths=width, linestyles=[linestyle])
        contour_meta[f"{level:.2f}"] = {
            "threshold": float(thresholds[level]),
            "area_km2": contour_area_km2(density, thresholds[level], extent),
        }
    target = future_reference(data, case_id)
    if target is not None:
        target_endpoint = target[forecast_step]
        target_km = target_endpoint / 1000.0
        ax.scatter(target_km[0], target_km[1], marker="x", color="black", s=48, linewidths=1.5, zorder=6)
        for level in levels:
            contour_meta[f"{level:.2f}"]["probability_of_containment"] = containment_for_density(density, thresholds[level], extent, target_endpoint)
            area = contour_meta[f"{level:.2f}"]["area_km2"]
            poc = 1.0 if contour_meta[f"{level:.2f}"]["probability_of_containment"] else 0.0
            contour_meta[f"{level:.2f}"]["search_area_efficiency"] = poc / max(area, 1e-9)
    add_scalebar(ax, extent)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Probability density")
    legend_handles = [
        Line2D([0], [0], color="#f3f3f3", linewidth=2.0, linestyle=CONTOUR_STYLES[0.5][0], label="Search Area 50%"),
        Line2D([0], [0], color="#f3f3f3", linewidth=2.0, linestyle=CONTOUR_STYLES[0.8][0], label="Search Area 80%"),
        Line2D([0], [0], color="#f3f3f3", linewidth=2.0, linestyle=CONTOUR_STYLES[0.95][0], label="Search Area 95%"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True)
    meta = {"levels": contour_meta, "extent_km": extent}
    if created_fig:
        fig.suptitle(title_with_mode(title or "SAR Search-Area Contours Derived from Proposed L-CEBM", bool(data.get("demo_mode", False))), y=0.98, fontsize=14)
        add_demo_watermark(fig, bool(data.get("demo_mode", False)))
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    paths = save_figure(fig, output_dir, "sar_search_area", config) if created_fig and output_dir else {}
    if created_fig:
        plt.close(fig)
    meta["paths"] = paths
    return meta
