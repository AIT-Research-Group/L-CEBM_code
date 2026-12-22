"""Shared styling and numerical helpers for result figures."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

DEMO_WATERMARK = "DEMONSTRATION ONLY - SYNTHETIC EXPECTED RESULT"

MODEL_DISPLAY_ORDER = [
    "OpenDrift Reference",
    "Endpoint-only CEBM",
    "MDN",
    "CVAE",
    "LSTM Deterministic",
    "Proposed L-CEBM",
]

MODEL_TO_ARRAY_KEY = {
    "OpenDrift Reference": "y_ref_opendrift",
    "Monte Carlo Reference": "y_ref_mc",
    "Endpoint-only CEBM": "y_pred_original_cebm",
    "Original CEBM": "y_pred_original_cebm",
    "MDN": "y_pred_mdn",
    "CVAE": "y_pred_cvae",
    "LSTM Deterministic": "y_pred_lstm",
    "Transformer Deterministic": "y_pred_transformer",
    "Proposed L-CEBM": "y_pred_lcebm",
}

MODEL_COLORS = {
    "OpenDrift Reference": "#4f4f4f",
    "Monte Carlo Reference": "#7a7d85",
    "Endpoint-only CEBM": "#a65628",
    "Original CEBM": "#a65628",
    "MDN": "#4c78a8",
    "CVAE": "#72b7b2",
    "LSTM Deterministic": "#e45756",
    "Transformer Deterministic": "#b279a2",
    "Proposed L-CEBM": "#2c7f5e",
}

CONTOUR_STYLES = {
    0.5: ("solid", 2.0),
    0.8: ((0, (6, 3)), 2.0),
    0.95: ((0, (1, 2)), 2.2),
}


def apply_figure_style() -> None:
    """Apply a consistent matplotlib-only publication style."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.linewidth": 0.9,
            "lines.linewidth": 1.5,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "axes.grid": False,
        }
    )


def ensure_output_dirs(output_dir: str | Path) -> tuple[Path, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    captions = out / "captions"
    captions.mkdir(parents=True, exist_ok=True)
    return out, captions


def add_demo_watermark(fig: plt.Figure, enabled: bool) -> None:
    if not enabled:
        return
    fig.text(
        0.5,
        0.5,
        DEMO_WATERMARK,
        color="#8c1d18",
        fontsize=28,
        ha="center",
        va="center",
        rotation=28,
        alpha=0.12,
        weight="bold",
        zorder=1000,
    )


def title_with_mode(title: str, demo_mode: bool) -> str:
    if not demo_mode:
        return title
    return f"{DEMO_WATERMARK}\n{title}"


def save_figure(fig: plt.Figure, output_dir: str | Path, stem: str, config: dict[str, Any]) -> dict[str, str]:
    out, _ = ensure_output_dirs(output_dir)
    paths: dict[str, str] = {}
    dpi = int(config.get("figure_dpi", 300))
    if config.get("save_png", True):
        png_path = out / f"{stem}.png"
        fig.savefig(png_path, dpi=dpi)
        paths["png"] = str(png_path)
    if config.get("save_pdf", True):
        pdf_path = out / f"{stem}.pdf"
        fig.savefig(pdf_path)
        paths["pdf"] = str(pdf_path)
    return paths


def save_caption(output_dir: str | Path, stem: str, caption: str) -> str:
    _, captions = ensure_output_dirs(output_dir)
    path = captions / f"{stem}_caption.txt"
    path.write_text(caption.strip() + "\n", encoding="utf-8")
    return str(path)


def draw_unavailable_panel(ax: plt.Axes, title: str, reason: str) -> None:
    ax.set_title(title, pad=8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(True)
    ax.text(
        0.5,
        0.56,
        "Panel unavailable",
        ha="center",
        va="center",
        fontsize=11,
        weight="bold",
        transform=ax.transAxes,
    )
    ax.text(0.5, 0.42, reason, ha="center", va="center", fontsize=9, color="#555555", transform=ax.transAxes, wrap=True)


def to_numpy(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value
    try:
        import torch

        if torch.is_tensor(value):
            return value.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(value)


def case_series(data: dict[str, Any], key: str, case_id: int) -> np.ndarray | None:
    arr = to_numpy(data.get(key))
    if arr is None:
        return None
    if arr.ndim == 4:
        return arr[case_id]
    if arr.ndim == 3:
        return arr[case_id]
    if arr.ndim == 2:
        return arr
    return None


def extract_endpoints(samples: np.ndarray, forecast_step: int = -1) -> np.ndarray:
    arr = np.asarray(samples)
    if arr.ndim == 4:
        return arr[:, :, forecast_step, :]
    if arr.ndim == 3:
        if arr.shape[-2] == 1:
            return arr[:, 0, :]
        return arr[:, forecast_step, :]
    if arr.ndim == 2:
        return arr
    raise ValueError(f"Unsupported sample shape: {arr.shape}")


def final_start_point(data: dict[str, Any], case_id: int) -> np.ndarray:
    x_past = to_numpy(data["x_past"])
    return np.asarray(x_past[case_id, -1, :2], dtype=float)


def future_reference(data: dict[str, Any], case_id: int) -> np.ndarray | None:
    y_true = to_numpy(data.get("y_true"))
    if y_true is None:
        reference = to_numpy(data.get("reference_trajectories"))
        if reference is None:
            reference = to_numpy(data.get("y_ref_opendrift"))
        if reference is None:
            reference = to_numpy(data.get("y_ref_mc"))
        if reference is None:
            return None
        return np.asarray(reference[case_id].mean(axis=0), dtype=float)
    return y_true[case_id]


def units_to_km(points: np.ndarray | None) -> np.ndarray | None:
    if points is None:
        return None
    return np.asarray(points, dtype=float) / 1000.0


def prepare_axis(ax: plt.Axes, title: str, x_label: str = "Easting / km", y_label: str = "Northing / km") -> None:
    ax.set_title(title, pad=8)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.tick_params(direction="out", length=3.2, width=0.8)


def draw_context(ax: plt.Axes, data: dict[str, Any], extent_km: tuple[float, float, float, float] | None = None) -> None:
    coastline = to_numpy(data.get("coastline"))
    if coastline is not None and coastline.size:
        coast = units_to_km(coastline)
        ax.plot(coast[:, 0], coast[:, 1], color="#545454", linewidth=1.1, label="Coastline")
        if extent_km is not None:
            ymin, ymax = extent_km[2], extent_km[3]
            ax.fill_betweenx([ymin, ymax], extent_km[0] - 5.0, coast[:, 0].min(), color="#e8e5dc", alpha=0.6)
    land_mask = to_numpy(data.get("land_mask"))
    if land_mask is not None and land_mask.ndim == 2 and extent_km is not None:
        ax.imshow(
            land_mask.T,
            origin="lower",
            extent=extent_km,
            cmap="Greys",
            alpha=0.18,
            interpolation="nearest",
            aspect="auto",
        )


def compute_extent(data: dict[str, Any], case_id: int, forecast_step: int = -1, padding_km: float = 1.0) -> tuple[float, float, float, float]:
    clouds: list[np.ndarray] = []
    for key in ["y_true", "reference_trajectories", "y_ref_opendrift", "y_ref_mc", "y_pred_original_cebm", "y_pred_mdn", "y_pred_cvae", "y_pred_lstm", "y_pred_transformer", "y_pred_lcebm", "coastline"]:
        arr = to_numpy(data.get(key))
        if arr is None:
            continue
        if key == "coastline":
            clouds.append(units_to_km(arr))
            continue
        sample = case_series(data, key, case_id)
        if sample is None:
            continue
        if sample.ndim == 3:
            clouds.append(units_to_km(sample.reshape(-1, 2)))
        elif sample.ndim == 2:
            clouds.append(units_to_km(sample))
    start = units_to_km(final_start_point(data, case_id).reshape(1, 2))
    clouds.append(start)
    merged = np.concatenate([c for c in clouds if c is not None and c.size], axis=0)
    xmin, ymin = merged.min(axis=0)
    xmax, ymax = merged.max(axis=0)
    if xmin == xmax:
        xmin -= 1.0
        xmax += 1.0
    if ymin == ymax:
        ymin -= 1.0
        ymax += 1.0
    return xmin - padding_km, xmax + padding_km, ymin - padding_km, ymax + padding_km


def gaussian_kernel1d(size: int = 7, sigma: float = 1.5) -> np.ndarray:
    x = np.arange(size, dtype=float) - (size - 1) / 2.0
    k = np.exp(-(x**2) / (2 * sigma**2))
    k /= k.sum()
    return k


def smooth_density(density: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    kernel = gaussian_kernel1d(size=7, sigma=sigma)
    smoothed = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), 0, density)
    smoothed = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), 1, smoothed)
    total = smoothed.sum()
    return smoothed / total if total > 0 else smoothed


def density_from_points(points_xy: np.ndarray, grid_size: int, extent_km: tuple[float, float, float, float], smooth: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = units_to_km(points_xy)
    xmin, xmax, ymin, ymax = extent_km
    hist, xedges, yedges = np.histogram2d(points[:, 0], points[:, 1], bins=grid_size, range=[[xmin, xmax], [ymin, ymax]])
    density = hist.astype(float)
    if density.sum() > 0:
        density /= density.sum()
    if smooth and density.any():
        density = smooth_density(density)
    xcenters = 0.5 * (xedges[:-1] + xedges[1:])
    ycenters = 0.5 * (yedges[:-1] + yedges[1:])
    return density, xcenters, ycenters


def deterministic_density(point_xy: np.ndarray, grid_size: int, extent_km: tuple[float, float, float, float], sigma_km: float = 0.35) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    point = units_to_km(np.asarray(point_xy, dtype=float).reshape(1, 2))[0]
    xmin, xmax, ymin, ymax = extent_km
    x = np.linspace(xmin, xmax, grid_size)
    y = np.linspace(ymin, ymax, grid_size)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    density = np.exp(-((xx - point[0]) ** 2 + (yy - point[1]) ** 2) / (2 * sigma_km**2))
    density /= density.sum()
    return density.T, x, y


def cumulative_thresholds(density: np.ndarray, levels: list[float]) -> dict[float, float]:
    flat = np.sort(density.ravel())[::-1]
    cumsum = np.cumsum(flat)
    thresholds: dict[float, float] = {}
    for level in levels:
        idx = np.searchsorted(cumsum, level, side="left")
        idx = min(idx, len(flat) - 1)
        thresholds[float(level)] = float(flat[idx])
    return thresholds


def contour_area_km2(density: np.ndarray, threshold: float, extent_km: tuple[float, float, float, float]) -> float:
    xmin, xmax, ymin, ymax = extent_km
    cell_area = ((xmax - xmin) / density.shape[0]) * ((ymax - ymin) / density.shape[1])
    return float((density >= threshold).sum() * cell_area)


def containment_for_density(density: np.ndarray, threshold: float, extent_km: tuple[float, float, float, float], point_xy: np.ndarray) -> bool:
    point = units_to_km(np.asarray(point_xy, dtype=float).reshape(1, 2))[0]
    xmin, xmax, ymin, ymax = extent_km
    ix = int(np.clip(np.searchsorted(np.linspace(xmin, xmax, density.shape[0] + 1), point[0]) - 1, 0, density.shape[0] - 1))
    iy = int(np.clip(np.searchsorted(np.linspace(ymin, ymax, density.shape[1] + 1), point[1]) - 1, 0, density.shape[1] - 1))
    return bool(density[ix, iy] >= threshold)


def add_start_marker(ax: plt.Axes, start_xy: np.ndarray) -> None:
    start_km = units_to_km(np.asarray(start_xy, dtype=float).reshape(1, 2))[0]
    ax.scatter(start_km[0], start_km[1], marker="*", s=90, color="#2ca02c", edgecolor="black", linewidth=0.6, zorder=5)


def add_true_trajectory(ax: plt.Axes, y_true: np.ndarray | None, label: str = "Reference trajectory") -> None:
    if y_true is None:
        return
    traj = units_to_km(y_true)
    ax.plot(traj[:, 0], traj[:, 1], color="black", linewidth=2.0, label=label, zorder=4)


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    def _default(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        if isinstance(obj, Path):
            return str(obj)
        return obj

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, default=_default), encoding="utf-8")


def report_model_metrics(evaluation_report: dict[str, Any], model_name: str) -> dict[str, Any]:
    models = evaluation_report.get("models", {})
    return models.get(model_name, {})


def metric_value(metrics: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in metrics:
            return metrics[key]
    return None


def available_reason(data: dict[str, Any], model_name: str) -> str:
    report = data.get("evaluation_report", {})
    metrics = report_model_metrics(report, model_name)
    if metrics.get("available", True):
        return "Prediction array missing"
    return str(metrics.get("reason", "not implemented or not evaluated"))


def add_scalebar(ax: plt.Axes, extent_km: tuple[float, float, float, float], length_km: float = 5.0) -> None:
    xmin, xmax, ymin, ymax = extent_km
    x0 = xmin + 0.06 * (xmax - xmin)
    y0 = ymin + 0.08 * (ymax - ymin)
    ax.plot([x0, x0 + length_km], [y0, y0], color="black", linewidth=2.4, solid_capstyle="butt")
    ax.text(x0 + length_km / 2.0, y0 + 0.03 * (ymax - ymin), f"{length_km:.0f} km", ha="center", va="bottom", fontsize=9)


def principal_axis(points_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    points = units_to_km(points_xy)
    if points.shape[0] < 3:
        return None
    centered = points - points.mean(axis=0, keepdims=True)
    cov = np.cov(centered.T)
    vals, vecs = np.linalg.eigh(cov)
    axis = vecs[:, np.argmax(vals)]
    return points.mean(axis=0), axis


def draw_principal_axis(ax: plt.Axes, points_xy: np.ndarray, scale_km: float = 1.3) -> None:
    axis_info = principal_axis(points_xy)
    if axis_info is None:
        return
    center, axis = axis_info
    delta = axis * scale_km
    ax.annotate(
        "",
        xy=(center[0] + delta[0], center[1] + delta[1]),
        xytext=(center[0] - delta[0], center[1] - delta[1]),
        arrowprops={"arrowstyle": "<->", "linewidth": 1.2, "color": "#4f4f4f"},
        zorder=6,
    )


def subplot_label(ax: plt.Axes, label: str) -> None:
    ax.text(0.01, 0.99, label, transform=ax.transAxes, ha="left", va="top", fontsize=11, weight="bold")


def model_order_from_config(config: dict[str, Any]) -> list[str]:
    return list(config.get("comparison_models", MODEL_DISPLAY_ORDER))
