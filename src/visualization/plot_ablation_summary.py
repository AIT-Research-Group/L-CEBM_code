"""Ablation comparison figure."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .figure_style import add_demo_watermark, apply_figure_style, save_figure, title_with_mode


def plot_ablation_summary(
    ablation_report: dict[str, Any],
    config: dict[str, Any],
    output_dir: str | None = None,
    ax: plt.Axes | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Render grouped ablation bars or a placeholder when unavailable."""
    apply_figure_style()
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(12.0, 5.0))
    else:
        fig = ax.figure
    assert ax is not None
    variants = list((ablation_report or {}).get("variants", {}).keys())
    metrics = ["minADE@K", "KDE_NLL", "Energy_Distance", "POC@80", "Inference_Time"]
    display_names = ["minADE@K", "KDE NLL", "Energy Distance", "POC@80", "Inference Time"]
    meta: dict[str, Any] = {"available": bool(variants), "caption": "Full L-CEBM should dominate the trade-off between accuracy, distribution quality, SAR containment, and runtime."}
    if not variants:
        ax.axis("off")
        ax.text(0.5, 0.56, "No ablation report available", ha="center", va="center", fontsize=13, weight="bold")
        ax.text(0.5, 0.42, "Provide outputs/ablation_report.json to replace this placeholder with real ablation results.", ha="center", va="center", fontsize=10, color="#555555")
    else:
        x = np.arange(len(variants))
        width = 0.14
        offsets = np.linspace(-2, 2, len(metrics)) * width
        colors = ["#2c7f5e", "#4c78a8", "#72b7b2", "#f28e2b", "#e45756"]
        for metric, label, offset, color in zip(metrics, display_names, offsets, colors):
            values = [float(ablation_report["variants"][variant].get(metric, np.nan)) for variant in variants]
            ax.bar(x + offset, values, width=width, label=label, color=color, edgecolor="#222222", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(variants, rotation=20, ha="right")
        ax.set_ylabel("Metric value")
        ax.legend(ncol=3, frameon=False, loc="upper right")
        if "Full L-CEBM" in variants:
            full_idx = variants.index("Full L-CEBM")
            ax.axvspan(full_idx - 0.45, full_idx + 0.45, color="#2c7f5e", alpha=0.08)
    if created_fig:
        fig.suptitle(title_with_mode(title or "Ablation Summary", bool(ablation_report.get("demo_mode", False))), y=0.98, fontsize=14)
        add_demo_watermark(fig, bool(ablation_report.get("demo_mode", False)))
        fig.tight_layout(rect=(0, 0, 1, 0.94))
    paths = save_figure(fig, output_dir, "ablation_summary", config) if created_fig and output_dir else {}
    if created_fig:
        plt.close(fig)
    meta["paths"] = paths
    return meta
