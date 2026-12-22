"""Inference-time comparison figure."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt

from .figure_style import add_demo_watermark, apply_figure_style, metric_value, report_model_metrics, save_figure, title_with_mode


def plot_computational_efficiency(
    evaluation_report: dict[str, Any],
    config: dict[str, Any],
    output_dir: str | None = None,
    ax: plt.Axes | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Compare inference-time cost across selected models."""
    apply_figure_style()
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(8.4, 4.6))
    else:
        fig = ax.figure
    assert ax is not None
    model_names = ["OpenDrift Reference", "Endpoint-only CEBM", "CVAE", "Proposed L-CEBM"]
    values = []
    available = []
    for name in model_names:
        metrics = report_model_metrics(evaluation_report, name)
        if not metrics or metrics.get("available", True) is False:
            values.append(0.0)
            available.append(False)
            continue
        runtime = metric_value(metrics, "Inference_Time", "inference_runtime")
        values.append(float(runtime) if runtime is not None else 0.0)
        available.append(runtime is not None)
    colors = ["#b4b8bf" if not ok else "#4c78a8" for ok in available]
    colors[-1] = "#2c7f5e" if available[-1] else colors[-1]
    bars = ax.bar(model_names, values, color=colors, edgecolor="#222222", linewidth=0.7)
    valid_values = [v for v, ok in zip(values, available) if ok and v > 0]
    if valid_values and max(valid_values) / max(min(valid_values), 1e-9) > 20:
        ax.set_yscale("log")
    ax.set_ylabel("Inference time / s")
    ax.set_title(title or "Computational Efficiency")
    ax.tick_params(axis="x", rotation=16)
    for bar, val, ok in zip(bars, values, available):
        label = "N/A" if not ok else f"{val:.3f}"
        ax.text(bar.get_x() + bar.get_width() / 2.0, max(val, 1e-4) * (1.03 if val > 0 else 1.0), label, ha="center", va="bottom", fontsize=8)
        if not ok:
            bar.set_hatch("//")
    ax.text(
        0.01,
        -0.24,
        "Original CEBM samples in endpoint/data space; Proposed L-CEBM samples in latent space.",
        transform=ax.transAxes,
        fontsize=9,
        color="#444444",
    )
    meta = {"models": {name: {"available": ok, "inference_time": value} for name, ok, value in zip(model_names, available, values)}}
    if created_fig:
        fig.suptitle(title_with_mode(title or "Computational Efficiency Comparison", bool(evaluation_report.get("demo_mode", False))), y=1.01, fontsize=14)
        add_demo_watermark(fig, bool(evaluation_report.get("demo_mode", False)))
        fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    paths = save_figure(fig, output_dir, "computational_efficiency", config) if created_fig and output_dir else {}
    if created_fig:
        plt.close(fig)
    meta["paths"] = paths
    return meta
