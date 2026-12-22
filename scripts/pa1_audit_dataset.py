"""WP1 audit (gate G1): forcing statistics, interpolation sanity, leeway-baseline error, reference floor.

Run from project root:  python scripts/pa1_audit_dataset.py
Writes outputs/PA1/data_audit.md and data_audit.json. Lengths in km.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/opendrift_v2"


def audit_split(name: str) -> dict:
    d = np.load(D / f"{name}.npz")
    ref, base = d["reference_trajectories"], d["leeway_baseline"]
    mean = ref.mean(1)
    env = np.concatenate([d["e_past"], d["e_future"]], 1)
    sanity = [json.loads(str(m))["interp_sanity"] for m in d["metadata_json"]]
    dist_ref = np.linalg.norm(ref - mean[:, None], axis=-1)
    e = ref[:, :, -1]
    c = e.mean(1, keepdims=True)
    r = np.linalg.norm(e - c, axis=-1)
    areas = {f"A{int(l*100)}_ref_km2": float((np.pi * np.quantile(r, l, axis=1) ** 2).mean()) for l in (0.5, 0.8, 0.95)}
    base_err = np.linalg.norm(base - mean, axis=-1)
    stationary_err = np.linalg.norm(mean, axis=-1)  # baseline = s0 (v10 situation)
    return {
        "n_cases": int(ref.shape[0]),
        "env_channel_std": np.round(env.reshape(-1, env.shape[-1]).std(0), 4).tolist(),
        "n_constant_channels": int((env.reshape(-1, env.shape[-1]).std(0) < 1e-6).sum()),
        "interp_current_rmse_ms": float(np.mean([s["current_rmse_ms"] for s in sanity])),
        "interp_current_std_ms": float(np.mean([s["current_std_ms"] for s in sanity])),
        "interp_wind_rmse_ms": float(np.mean([s["wind_rmse_ms"] for s in sanity])),
        "interp_wind_std_ms": float(np.mean([s["wind_std_ms"] for s in sanity])),
        "drift_distance_km": float(np.linalg.norm(mean[:, -1], axis=-1).mean()),
        "leeway_baseline_ADE_km": float(base_err.mean()),
        "leeway_baseline_FDE_km": float(base_err[:, -1].mean()),
        "leeway_baseline_FDE_per_case_km": np.round(base_err[:, -1], 2).tolist(),
        "stationary_baseline_FDE_km": float(stationary_err[:, -1].mean()),
        "reference_floor_ADE_km": float(dist_ref.mean()),
        "reference_floor_FDE_km": float(dist_ref[:, :, -1].mean()),
        **areas,
    }


def main() -> None:
    res = {s: audit_split(s) for s in ("train", "val", "test")}
    out = ROOT / "outputs/PA1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_audit.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    lines = ["# PA1 data audit (gate G1)", "", "Lengths in km. Test split shown for completeness of data checks only (no model is evaluated here).", "",
             "| Quantity | train | val | test |", "|---|---:|---:|---:|"]
    keys = ["n_cases", "n_constant_channels", "interp_current_rmse_ms", "interp_current_std_ms", "interp_wind_rmse_ms", "interp_wind_std_ms",
            "drift_distance_km", "stationary_baseline_FDE_km", "leeway_baseline_ADE_km", "leeway_baseline_FDE_km",
            "reference_floor_ADE_km", "reference_floor_FDE_km", "A50_ref_km2", "A80_ref_km2", "A95_ref_km2"]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(f"{res[s][k]:.3f}" if isinstance(res[s][k], float) else str(res[s][k]) for s in ("train", "val", "test")) + " |")
    (out / "data_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("val baseline FDE per case:", res["val"]["leeway_baseline_FDE_per_case_km"])


if __name__ == "__main__":
    main()
