"""High-level visualization pipeline and expected-results dashboard."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from src.utils.config import ensure_dir

from .figure_style import (
    DEMO_WATERMARK,
    MODEL_DISPLAY_ORDER,
    add_demo_watermark,
    apply_figure_style,
    ensure_output_dirs,
    save_caption,
    save_figure,
    save_json,
    title_with_mode,
)
from .plot_ablation_summary import plot_ablation_summary
from .plot_computational_efficiency import plot_computational_efficiency
from .plot_latent_energy_landscape import plot_latent_energy_landscape
from .plot_probability_heatmaps import plot_probability_heatmaps
from .plot_quantitative_table import plot_quantitative_table
from .plot_sar_search_area import plot_sar_search_area
from .plot_trajectory_comparison import plot_trajectory_comparison
from .plot_uncertainty_contours import plot_uncertainty_contours

CAPTIONS = {
    "trajectory_comparison": "Trajectory comparison across forecasting paradigms. The endpoint-level Original CEBM captures endpoint uncertainty but does not reconstruct continuous drift evolution, whereas the Proposed L-CEBM combines latent-space energy modeling, the Plan Module, and the Continuous Trajectory Decoder to generate a continuous ensemble of plausible drift trajectories that approximates the OpenDrift Reference.",
    "probability_heatmaps": "Probability heatmaps at the selected forecast horizon. Each panel visualizes the forecast-position probability density implied by the model outputs and illustrates how the Proposed L-CEBM better preserves multimodal, non-Gaussian uncertainty relative to the OpenDrift Reference than smoother learned alternatives.",
    "uncertainty_contours": "Cumulative probability contours at 50%, 80%, and 95%. The figure contrasts a simplified Gaussian geometry, endpoint-level Original CEBM uncertainty, and the Proposed L-CEBM trajectory-based uncertainty geometry.",
    "quantitative_comparison_table": "Quantitative comparison of trajectory accuracy, distribution quality, SAR-oriented containment, and computational cost. Lower-is-better and higher-is-better metrics are indicated by arrows in the table header.",
    "computational_efficiency": "Computational efficiency comparison. Proposed L-CEBM reduces sampling cost by performing Langevin dynamics in latent space rather than endpoint/data space, while preserving non-Gaussian uncertainty modeling.",
    "sar_search_area": "SAR-oriented search-region visualization. Probability contours are interpreted as nested operational search-priority regions, with the 50%, 80%, and 95% contours corresponding to progressively broader search effort.",
    "latent_energy_landscape": "Latent energy landscape of the Proposed L-CEBM. Low-energy regions correspond to plausible latent beliefs and concentrate posterior and model-sampled latent drift modes, while higher-energy regions indicate less plausible hypotheses.",
    "ablation_summary": "Ablation summary illustrating the contribution of context encoding, the Plan Module, physics-guided training terms, map feasibility, and latent-space energy modeling to trajectory accuracy, distribution quality, SAR containment, and inference cost.",
    "expected_results_dashboard": "Integrated result dashboard summarizing trajectory ensembles, probability heatmaps, uncertainty contours, quantitative metrics, computational efficiency, and SAR search-region geometry for the Proposed L-CEBM.",
}


def _random_walk_noise(rng: np.random.Generator, steps: int, scale: float, samples: int) -> np.ndarray:
    noise = rng.normal(scale=scale, size=(samples, steps, 2))
    return np.cumsum(noise, axis=1)


def generate_demo_visualization_data(config: dict[str, Any]) -> dict[str, Any]:
    """Generate synthetic but clearly labeled demonstration data for visualization smoke tests."""
    viz = config.get("visualization", config)
    seed = int(viz.get("random_seed", 42))
    rng = np.random.default_rng(seed)
    n_cases = 3
    t_past = 12
    t_future = 24
    k = 48
    state_dim = 6

    x_past = np.zeros((n_cases, t_past, state_dim), dtype=np.float32)
    y_true = np.zeros((n_cases, t_future, 2), dtype=np.float32)
    y_ref_mc = np.zeros((n_cases, k, t_future, 2), dtype=np.float32)
    y_pred_lcebm = np.zeros((n_cases, k, t_future, 2), dtype=np.float32)
    y_pred_original_cebm = np.zeros((n_cases, k, 1, 2), dtype=np.float32)
    y_pred_mdn = np.zeros((n_cases, k, t_future, 2), dtype=np.float32)
    y_pred_cvae = np.zeros((n_cases, k, t_future, 2), dtype=np.float32)
    y_pred_lstm = np.zeros((n_cases, 1, t_future, 2), dtype=np.float32)

    t = np.linspace(0.0, 1.0, t_future, dtype=np.float32)
    tp = np.linspace(-0.55, 0.0, t_past, dtype=np.float32)
    coastline = np.column_stack(
        [
            np.full(140, -1.8, dtype=np.float32) * 1000.0 + 140.0 * np.sin(np.linspace(0, 2.5 * np.pi, 140)),
            np.linspace(-6.0, 6.0, 140, dtype=np.float32) * 1000.0,
        ]
    ).astype(np.float32)

    for case in range(n_cases):
        start = np.array([200.0 * case, -350.0 + 240.0 * case], dtype=np.float32)
        base_past = np.column_stack(
            [
                start[0] + 1800.0 * tp + 220.0 * np.sin(2 * np.pi * tp),
                start[1] + 700.0 * tp + 160.0 * np.cos(2 * np.pi * tp),
            ]
        )
        x_past[case, :, :2] = base_past
        x_past[case, :, 2:4] = np.gradient(base_past, axis=0)
        x_past[case, :, 4:] = case + 1

        mode_offsets = np.array([[4200.0, 1300.0], [6100.0, -1400.0], [7800.0, 2600.0]], dtype=np.float32)
        reference_samples = []
        for sample_idx in range(k):
            mode = sample_idx % 3
            heavy_tail = 1.0 + 0.55 * (sample_idx % 7 == 0)
            curve = np.column_stack(
                [
                    start[0] + mode_offsets[mode, 0] * t + 420.0 * np.sin((1.1 + 0.2 * mode) * np.pi * t),
                    start[1] + mode_offsets[mode, 1] * t + 720.0 * np.sin((0.7 + 0.18 * mode) * np.pi * t**1.2),
                ]
            )
            curve += _random_walk_noise(rng, t_future, scale=heavy_tail * 55.0, samples=1)[0]
            reference_samples.append(curve)
        y_ref_mc[case] = np.asarray(reference_samples, dtype=np.float32)
        y_true[case] = y_ref_mc[case, rng.integers(0, k)]

        lcebm = y_ref_mc[case] + _random_walk_noise(rng, t_future, scale=28.0, samples=k)
        y_pred_lcebm[case] = lcebm.astype(np.float32)

        mdn = 0.65 * y_ref_mc[case] + 0.35 * y_ref_mc[case].mean(axis=0, keepdims=True) + _random_walk_noise(rng, t_future, scale=30.0, samples=k)
        y_pred_mdn[case] = mdn.astype(np.float32)

        cvae = np.repeat(y_ref_mc[case].mean(axis=0, keepdims=True), k, axis=0)
        cvae += _random_walk_noise(rng, t_future, scale=45.0, samples=k)
        y_pred_cvae[case] = cvae.astype(np.float32)

        y_pred_original_cebm[case, :, 0] = y_ref_mc[case, :, -1] + rng.normal(scale=260.0, size=(k, 2))
        lstm_traj = y_ref_mc[case].mean(axis=0, keepdims=True)
        y_pred_lstm[case] = lstm_traj.astype(np.float32)

    evaluation_report = {
        "demo_mode": True,
        "models": {
            "OpenDrift Reference": {"available": True, "ADE": 84.3, "FDE": 92.5, "POC@80": 0.91, "POC@95": 0.97, "Area@80": 23.8, "Inference_Time": 1.82, "Samples_per_second": 35.0},
            "Endpoint-only CEBM": {"available": True, "ADE": 166.4, "FDE": 121.7, "minADE@20": 103.2, "minFDE@20": 78.4, "KDE_NLL": 1.92, "Energy_Distance": 118.5, "POC@80": 0.82, "POC@95": 0.90, "Area@80": 29.4, "Inference_Time": 1.47, "Samples_per_second": 52.0},
            "MDN": {"available": True, "ADE": 121.8, "FDE": 108.7, "minADE@20": 89.7, "minFDE@20": 74.3, "KDE_NLL": 1.71, "Energy_Distance": 95.8, "MMD": 0.084, "POC@80": 0.79, "POC@95": 0.88, "Area@80": 31.8, "Inference_Time": 0.16, "Samples_per_second": 435.0},
            "CVAE": {"available": True, "ADE": 129.6, "FDE": 114.1, "minADE@20": 92.4, "minFDE@20": 77.8, "KDE_NLL": 1.88, "Energy_Distance": 102.3, "MMD": 0.091, "POC@80": 0.77, "POC@95": 0.87, "Area@80": 34.5, "Inference_Time": 0.14, "Samples_per_second": 468.0},
            "LSTM Deterministic": {"available": True, "ADE": 154.8, "FDE": 149.1, "minADE@20": 154.8, "minFDE@20": 149.1, "KDE_NLL": 2.41, "Energy_Distance": 132.7, "POC@80": 0.58, "POC@95": 0.63, "Area@80": 8.1, "Inference_Time": 0.03, "Samples_per_second": 2200.0},
            "Proposed L-CEBM": {"available": True, "ADE": 97.1, "FDE": 88.4, "minADE@20": 69.8, "minFDE@20": 57.9, "KDE_NLL": 1.36, "Energy_Distance": 74.2, "MMD": 0.041, "POC@80": 0.89, "POC@95": 0.95, "Area@80": 21.6, "Search-area_efficiency": 0.041, "Inference_Time": 0.19, "Samples_per_second": 366.0},
        },
    }
    ablation_report = {
        "demo_mode": True,
        "variants": {
            "Full L-CEBM": {"minADE@K": 69.8, "KDE_NLL": 1.36, "Energy_Distance": 74.2, "POC@80": 0.89, "Inference_Time": 0.19},
            "Without context encoder": {"minADE@K": 84.9, "KDE_NLL": 1.74, "Energy_Distance": 92.1, "POC@80": 0.82, "Inference_Time": 0.17},
            "Without Plan Module": {"minADE@K": 91.3, "KDE_NLL": 1.89, "Energy_Distance": 99.4, "POC@80": 0.80, "Inference_Time": 0.16},
            "Without physics loss": {"minADE@K": 80.8, "KDE_NLL": 1.61, "Energy_Distance": 87.0, "POC@80": 0.84, "Inference_Time": 0.18},
            "Without map feasibility loss": {"minADE@K": 77.4, "KDE_NLL": 1.55, "Energy_Distance": 82.7, "POC@80": 0.83, "Inference_Time": 0.18},
            "Gaussian latent instead of LB-EBM": {"minADE@K": 88.1, "KDE_NLL": 1.93, "Energy_Distance": 104.8, "POC@80": 0.78, "Inference_Time": 0.11},
            "Data-space CEBM instead of latent-space EBM": {"minADE@K": 94.6, "KDE_NLL": 1.98, "Energy_Distance": 108.3, "POC@80": 0.79, "Inference_Time": 1.42},
            "Different Langevin steps": {"minADE@K": 75.3, "KDE_NLL": 1.48, "Energy_Distance": 79.9, "POC@80": 0.86, "Inference_Time": 0.26},
        },
    }

    grid_x = np.linspace(-3.2, 3.2, 120)
    grid_y = np.linspace(-3.0, 3.0, 120)
    xx, yy = np.meshgrid(grid_x, grid_y, indexing="xy")
    energy = 0.35 * (xx**2 + 1.3 * yy**2) - 1.6 * np.exp(-((xx - 1.1) ** 2 + (yy + 0.4) ** 2) / 0.9) - 1.2 * np.exp(-((xx + 0.8) ** 2 + (yy - 1.0) ** 2) / 0.7)
    latent_demo = {
        "grid_x": xx,
        "grid_y": yy,
        "energy": energy,
        "z_pos": rng.normal(loc=(0.8, -0.3), scale=(0.35, 0.3), size=(22, 2)),
        "z_neg": rng.normal(loc=(-0.9, 0.9), scale=(0.5, 0.45), size=(22, 2)),
        "z_samples": np.vstack(
            [
                rng.normal(loc=(0.9, -0.2), scale=(0.42, 0.32), size=(16, 2)),
                rng.normal(loc=(-0.6, 0.8), scale=(0.36, 0.26), size=(12, 2)),
            ]
        ),
    }

    return {
        "demo_mode": True,
        "y_true": y_true,
        "y_ref_opendrift": y_ref_mc,
        "y_ref_mc": y_ref_mc,
        "y_pred_lcebm": y_pred_lcebm,
        "y_pred_original_cebm": y_pred_original_cebm,
        "y_pred_mdn": y_pred_mdn,
        "y_pred_cvae": y_pred_cvae,
        "y_pred_lstm": y_pred_lstm,
        "x_past": x_past,
        "coastline": coastline,
        "evaluation_report": evaluation_report,
        "ablation_report": ablation_report,
        "latent_demo": latent_demo,
        "metadata": {"banner": DEMO_WATERMARK},
    }


def _load_npz(path: Path) -> dict[str, Any]:
    arrays = np.load(path, allow_pickle=False)
    return {key: arrays[key] for key in arrays.files}


def _load_json(path: Path) -> dict[str, Any]:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def load_visualization_inputs(config: dict[str, Any], demo_mode: bool = False) -> dict[str, Any]:
    """Load official visualization inputs or synthetic demo data."""
    viz = config.get("visualization", config)
    if demo_mode:
        return generate_demo_visualization_data(config)

    report_path = Path(viz["evaluation_report"])
    pred_path = Path(viz["predictions_file"])
    ref_path = Path(viz["reference_file"])
    if not report_path.exists():
        raise FileNotFoundError(f"Missing evaluation report: {report_path}. Use --demo-mode for synthetic layout testing.")
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing predictions file: {pred_path}. Run scripts/evaluate.py first or use --demo-mode.")
    if not ref_path.exists():
        raise FileNotFoundError(f"Missing reference file: {ref_path}. Run scripts/evaluate.py first or use --demo-mode.")

    report = _load_json(report_path)
    data = _load_npz(pred_path)
    ref = _load_npz(ref_path)
    merged: dict[str, Any] = {**ref, **data}
    merged["evaluation_report"] = report
    ablation_path = Path(viz.get("ablation_report", ""))
    if ablation_path and ablation_path.exists():
        merged["ablation_report"] = _load_json(ablation_path)
    else:
        merged["ablation_report"] = {"demo_mode": False, "variants": {}}
        warnings.warn("Ablation report not found; ablation_summary figure will use a placeholder panel.")
    merged["demo_mode"] = bool(report.get("demo_mode", False))
    return merged


def _save_captions(output_dir: str | Path) -> dict[str, str]:
    paths = {}
    for stem, caption in CAPTIONS.items():
        paths[stem] = save_caption(output_dir, stem, caption)
    return paths


def _load_official_latent_inputs(config: dict[str, Any]) -> tuple[Any, Any]:
    viz = config.get("visualization", config)
    checkpoint = Path(viz.get("checkpoint", ""))
    if not checkpoint.exists():
        return None, None
    try:
        import torch
        from torch.utils.data import DataLoader

        from src.data.dataset import SyntheticSARDataset, move_batch_to_device
        from src.models.full_model import PhysicsGuidedTransformerLBEBM
        from src.training.checkpointing import load_checkpoint
        from src.utils.device import get_device
        from src.utils.config import load_config

        base_cfg_path = Path(viz.get("base_config", "configs/default.yaml"))
        base_cfg = load_config(base_cfg_path)
        device = get_device(base_cfg.get("device", "auto"))
        model = PhysicsGuidedTransformerLBEBM(base_cfg).to(device)
        load_checkpoint(checkpoint, model, device)
        loader = DataLoader(SyntheticSARDataset(base_cfg["data"]["root"], "test"), batch_size=1)
        batch = next(iter(loader))
        batch = move_batch_to_device(batch, device)
        return model, batch
    except Exception as exc:  # pragma: no cover - graceful fallback for missing torch assets
        short = str(exc).splitlines()[0]
        warnings.warn(f"Could not load latent energy inputs from checkpoint: {short}")
        return None, None


def make_expected_results_dashboard(
    data: dict[str, Any],
    evaluation_report: dict[str, Any],
    config: dict[str, Any],
    case_id: int = 0,
    forecast_step: int = -1,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Assemble a multi-panel scientific dashboard."""
    viz = config.get("visualization", config)
    apply_figure_style()
    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(4, 12, height_ratios=[1.3, 1.0, 1.0, 0.26], hspace=0.5, wspace=0.35)

    ax_traj = [fig.add_subplot(gs[0, i * 2 : (i + 1) * 2]) for i in range(6)]
    plot_trajectory_comparison(data, viz, case_id=case_id, axes=ax_traj)

    ax_heat = [fig.add_subplot(gs[1, i * 2 : (i + 1) * 2]) for i in range(6)]
    plot_probability_heatmaps(data, viz, forecast_step=forecast_step, case_id=case_id, axes=ax_heat)

    ax_contour = [fig.add_subplot(gs[2, 0:2]), fig.add_subplot(gs[2, 2:4]), fig.add_subplot(gs[2, 4:6])]
    plot_uncertainty_contours(data, viz, forecast_step=forecast_step, case_id=case_id, axes=ax_contour)

    ax_table = fig.add_subplot(gs[2, 6:8])
    plot_quantitative_table(evaluation_report, viz, ax=ax_table, title="Quantitative metrics")

    ax_runtime = fig.add_subplot(gs[2, 8:10])
    plot_computational_efficiency(evaluation_report, viz, ax=ax_runtime, title="Runtime")

    ax_sar = fig.add_subplot(gs[2, 10:12])
    plot_sar_search_area(data, viz, case_id=case_id, forecast_step=forecast_step, ax=ax_sar, title="SAR contours")

    ax_conclusion = fig.add_subplot(gs[3, :])
    ax_conclusion.axis("off")
    conclusion_lines = [
        "L-CEBM extends endpoint CEBM to continuous trajectory forecasting.",
        "Latent-space energy modeling preserves non-Gaussian uncertainty.",
        "Latent Langevin sampling reduces computational cost.",
        "SAR contours support probabilistic search-region planning.",
    ]
    ax_conclusion.text(
        0.01,
        0.62,
        "Results Summary",
        fontsize=13,
        weight="bold",
        ha="left",
        va="center",
        transform=ax_conclusion.transAxes,
    )
    ax_conclusion.text(
        0.01,
        0.1,
        "\n".join(f"- {line}" for line in conclusion_lines),
        fontsize=11,
        ha="left",
        va="bottom",
        transform=ax_conclusion.transAxes,
    )

    fig.suptitle(title_with_mode("Expected Results Dashboard for Proposed L-CEBM", bool(data.get("demo_mode", False))), y=0.995, fontsize=16)
    add_demo_watermark(fig, bool(data.get("demo_mode", False)))
    fig.subplots_adjust(left=0.035, right=0.985, top=0.965, bottom=0.04)
    paths = save_figure(fig, output_dir, "expected_results_dashboard", viz) if output_dir else {}
    plt.close(fig)
    return {"paths": paths, "conclusions": conclusion_lines}


def generate_result_visualizations(
    config: dict[str, Any],
    demo_mode: bool = False,
    case_id: int = 0,
    forecast_step: int = -1,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Generate all required result figures, captions, and metadata."""
    viz = dict(config.get("visualization", {}))
    viz["demo_mode"] = demo_mode or bool(viz.get("demo_mode", False))
    out_dir = ensure_dir(output_dir or viz.get("output_dir", "outputs/figures"))
    ensure_output_dirs(out_dir)
    data = load_visualization_inputs({"visualization": viz}, demo_mode=viz["demo_mode"])
    evaluation_report = data.get("evaluation_report", {"demo_mode": viz["demo_mode"], "models": {}})
    ablation_report = data.get("ablation_report", {"demo_mode": viz["demo_mode"], "variants": {}})

    figure_meta: dict[str, Any] = {
        "demo_mode": bool(viz["demo_mode"]),
        "title_prefix": DEMO_WATERMARK if viz["demo_mode"] else "",
        "warnings": [],
    }

    figure_meta["trajectory_comparison"] = plot_trajectory_comparison(data, viz, case_id=case_id, output_dir=str(out_dir))
    figure_meta["probability_heatmaps"] = plot_probability_heatmaps(data, viz, forecast_step=forecast_step, case_id=case_id, output_dir=str(out_dir))
    figure_meta["uncertainty_contours"] = plot_uncertainty_contours(data, viz, forecast_step=forecast_step, case_id=case_id, output_dir=str(out_dir))
    figure_meta["quantitative_comparison_table"] = plot_quantitative_table(evaluation_report, viz, output_dir=str(out_dir))
    figure_meta["computational_efficiency"] = plot_computational_efficiency(evaluation_report, viz, output_dir=str(out_dir))
    figure_meta["sar_search_area"] = plot_sar_search_area(data, viz, case_id=case_id, forecast_step=forecast_step, output_dir=str(out_dir))

    if viz["demo_mode"]:
        figure_meta["latent_energy_landscape"] = plot_latent_energy_landscape(None, {"latent_demo": data["latent_demo"]}, viz, output_dir=str(out_dir))
    else:
        model, batch = _load_official_latent_inputs({"visualization": viz})
        figure_meta["latent_energy_landscape"] = plot_latent_energy_landscape(model, batch, viz, output_dir=str(out_dir))
    figure_meta["ablation_summary"] = plot_ablation_summary(ablation_report, viz, output_dir=str(out_dir))
    figure_meta["expected_results_dashboard"] = make_expected_results_dashboard(data, evaluation_report, {"visualization": viz}, case_id=case_id, forecast_step=forecast_step, output_dir=str(out_dir))
    figure_meta["captions"] = _save_captions(out_dir)
    save_json(out_dir / "figure_data.json", figure_meta)
    return figure_meta
