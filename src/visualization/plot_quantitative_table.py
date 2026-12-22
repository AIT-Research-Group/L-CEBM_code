"""Publication-style quantitative comparison table."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt

from .figure_style import add_demo_watermark, apply_figure_style, metric_value, model_order_from_config, report_model_metrics, save_figure, title_with_mode


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(f) >= 1000:
        return f"{f:,.1f}"
    if abs(f) >= 100:
        return f"{f:.2f}"
    return f"{f:.{digits}f}"


def plot_quantitative_table(
    evaluation_report: dict[str, Any],
    config: dict[str, Any],
    output_dir: str | None = None,
    ax: plt.Axes | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Render the comparison table into an image."""
    apply_figure_style()
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(19, 5.2))
    else:
        fig = ax.figure
    assert ax is not None
    ax.axis("off")

    columns = [
        ("ADE ↓", ("ADE",)),
        ("FDE ↓", ("FDE",)),
        ("minADE@K ↓", ("minADE@20", "minADE@K")),
        ("minFDE@K ↓", ("minFDE@20", "minFDE@K")),
        ("KDE NLL ↓", ("KDE_NLL",)),
        ("Energy Distance ↓", ("Energy_Distance", "EnergyDistance")),
        ("MMD ↓", ("MMD",)),
        ("Wasserstein ↓", ("Wasserstein",)),
        ("POC@80 ↑", ("POC@80", "containment_0.8")),
        ("POC@95 ↑", ("POC@95", "containment_0.95")),
        ("Area@80 ↓", ("Area@80", "area_coverage_0.8")),
        ("Search-area efficiency ↑", ("Search-area_efficiency", "search_area_efficiency_0.8")),
        ("Inference Time / s ↓", ("Inference_Time", "inference_runtime")),
        ("Samples/s ↑", ("Samples_per_second", "samples_per_second")),
    ]

    order = model_order_from_config(config)
    rows: list[list[str]] = []
    row_labels: list[str] = []
    meta: dict[str, Any] = {"rows": {}}
    for model_name in order:
        metrics = report_model_metrics(evaluation_report, model_name)
        row_labels.append(model_name)
        if not metrics:
            rows.append(["N/A"] * len(columns))
            meta["rows"][model_name] = {"available": False, "reason": "not implemented or not evaluated"}
            continue
        if metrics.get("available", True) is False:
            rows.append(["N/A"] * len(columns))
            meta["rows"][model_name] = {"available": False, "reason": metrics.get("reason", "not implemented or not evaluated")}
            continue
        row = [_fmt(metric_value(metrics, *aliases)) for _, aliases in columns]
        rows.append(row)
        meta["rows"][model_name] = {"available": True}

    table = ax.table(
        cellText=rows,
        rowLabels=row_labels,
        colLabels=[label for label, _ in columns],
        loc="center",
        cellLoc="center",
        rowLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.2)
    table.scale(1.0, 1.5)
    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor("#e9eff6")
            cell.set_text_props(weight="bold")
        if col == -1:
            cell.set_facecolor("#f5f5f5")
            cell.set_text_props(weight="bold")
    if "Proposed L-CEBM" in row_labels:
        proposed_row = row_labels.index("Proposed L-CEBM") + 1
        for col in range(-1, len(columns)):
            cell = table[(proposed_row, col)]
            cell.set_edgecolor("#2c7f5e")
            cell.set_linewidth(1.4)
            cell.set_text_props(weight="bold")

    if created_fig:
        fig.suptitle(title_with_mode(title or "Quantitative Comparison Across Forecasting Models", bool(evaluation_report.get("demo_mode", False))), y=0.98, fontsize=14)
        add_demo_watermark(fig, bool(evaluation_report.get("demo_mode", False)))
        fig.tight_layout(rect=(0, 0, 1, 0.92))

    paths = save_figure(fig, output_dir, "quantitative_comparison_table", config) if created_fig and output_dir else {}
    if created_fig:
        plt.close(fig)
    meta["paths"] = paths
    return meta
