"""Convert OpenDrift outputs into ensemble-level training datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from src.physics.environmental_forcing import build_environment_feature_matrix

try:  # Optional: typically available when OpenDrift is installed.
    import xarray as xr
except ImportError:  # pragma: no cover - optional dependency
    xr = None


EARTH_RADIUS_M = 6_371_000.0


def lonlat_to_local_enu(lon: np.ndarray, lat: np.ndarray, lon0: float, lat0: float) -> tuple[np.ndarray, np.ndarray]:
    """Convert lon/lat to a local ENU frame using an equirectangular approximation."""
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    lon_rad = np.deg2rad(lon)
    lat_rad = np.deg2rad(lat)
    lon0_rad = np.deg2rad(float(lon0))
    lat0_rad = np.deg2rad(float(lat0))
    x = EARTH_RADIUS_M * (lon_rad - lon0_rad) * np.cos(lat0_rad)
    y = EARTH_RADIUS_M * (lat_rad - lat0_rad)
    return x.astype(np.float32), y.astype(np.float32)


def local_enu_to_lonlat(x: np.ndarray, y: np.ndarray, lon0: float, lat0: float) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`lonlat_to_local_enu`."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    lon0_rad = np.deg2rad(float(lon0))
    lat0_rad = np.deg2rad(float(lat0))
    lon = lon0_rad + x / (EARTH_RADIUS_M * np.cos(lat0_rad))
    lat = lat0_rad + y / EARTH_RADIUS_M
    return np.rad2deg(lon).astype(np.float32), np.rad2deg(lat).astype(np.float32)


def waypoint_indices(future_len: int, fractions: Iterable[float] | None = None) -> np.ndarray:
    fracs = list(fractions or (0.25, 0.5, 0.75, 1.0))
    idx = [max(0, min(future_len - 1, int(round(f * (future_len - 1))))) for f in fracs]
    return np.asarray(idx, dtype=np.int64)


def extract_waypoints(reference_trajectories: np.ndarray, fractions: Iterable[float] | None = None) -> np.ndarray:
    idx = waypoint_indices(reference_trajectories.shape[1], fractions)
    return reference_trajectories[:, idx, :]


def _soft_density(points_xy: np.ndarray, extent: tuple[float, float, float, float], grid_size: int) -> np.ndarray:
    xmin, xmax, ymin, ymax = extent
    hist, _, _ = np.histogram2d(points_xy[:, 0], points_xy[:, 1], bins=grid_size, range=[[xmin, xmax], [ymin, ymax]])
    hist = hist.astype(np.float32)
    total = float(hist.sum())
    return hist / total if total > 0 else hist


def build_probability_grids(trajectories: np.ndarray, grid_size: int = 64) -> tuple[np.ndarray, dict[str, float]]:
    """Build per-time probability grids from an ensemble trajectory tensor."""
    mins = trajectories.reshape(-1, 2).min(axis=0)
    maxs = trajectories.reshape(-1, 2).max(axis=0)
    pad = 0.15 * np.maximum(maxs - mins, 1.0)
    extent = (float(mins[0] - pad[0]), float(maxs[0] + pad[0]), float(mins[1] - pad[1]), float(maxs[1] + pad[1]))
    grids = np.stack([_soft_density(trajectories[:, t, :], extent, grid_size) for t in range(trajectories.shape[1])], axis=0)
    meta = {
        "xmin": extent[0],
        "xmax": extent[1],
        "ymin": extent[2],
        "ymax": extent[3],
        "grid_size": float(grid_size),
    }
    return grids.astype(np.float32), meta


def load_raw_opendrift_case(path: str | Path) -> dict[str, Any]:
    """Load a raw OpenDrift case from `.npz` or `.nc`."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        arr = np.load(path, allow_pickle=False)
        return {key: arr[key] for key in arr.files}
    if path.suffix.lower() in {".nc", ".nc4", ".netcdf"}:
        if xr is None:
            raise ImportError("xarray is required to read NetCDF OpenDrift outputs.")
        ds = xr.open_dataset(path)
        payload = {name: ds[name].values for name in ds.data_vars}
        payload.update({name: ds[name].values for name in ds.coords if name not in payload})
        return payload
    raise ValueError(f"Unsupported OpenDrift raw format: {path}")


def _velocity_and_acceleration(mean_path_xy: np.ndarray, dt_seconds: float) -> tuple[np.ndarray, np.ndarray]:
    vel = np.gradient(mean_path_xy, dt_seconds, axis=0)
    acc = np.gradient(vel, dt_seconds, axis=0)
    return vel.astype(np.float32), acc.astype(np.float32)


def _object_meta_vector(raw: dict[str, Any], category_lookup: dict[str, int] | None = None) -> np.ndarray:
    category = str(raw.get("object_category", raw.get("default_category", "person-in-water")))
    beta = float(np.asarray(raw.get("leeway_beta", 0.02)).reshape(-1)[0])
    position_uncertainty_m = float(np.asarray(raw.get("initial_position_uncertainty_m", 0.0)).reshape(-1)[0])
    time_uncertainty_min = float(np.asarray(raw.get("initial_time_uncertainty_minutes", 0.0)).reshape(-1)[0])
    if category_lookup is None:
        category_lookup = {"person-in-water": 0, "life-raft": 1, "debris": 2}
    category_index = float(category_lookup.get(category, len(category_lookup)))
    scale = max(1.0, float(len(category_lookup)))
    return np.asarray(
        [
            category_index / scale,
            beta,
            position_uncertainty_m / 1000.0,
            time_uncertainty_min / 60.0,
        ],
        dtype=np.float32,
    )


def convert_raw_case_to_standard(
    raw: dict[str, Any],
    cfg: dict[str, Any],
    case_id: str | int,
    case_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert one raw OpenDrift case into the project ensemble format."""
    dcfg = cfg["data"]
    lon = np.asarray(raw["lon"], dtype=np.float32)
    lat = np.asarray(raw["lat"], dtype=np.float32)
    if lon.ndim != 2 or lat.ndim != 2:
        raise ValueError("Expected raw lon/lat arrays with shape [ensemble_size, total_steps].")

    past_len = int(dcfg["past_len"])
    future_len = int(dcfg["future_len"])
    total_steps = past_len + future_len
    if lon.shape[1] < total_steps:
        raise ValueError(f"Raw case has only {lon.shape[1]} time steps; need at least {total_steps}.")

    lon = lon[:, :total_steps]
    lat = lat[:, :total_steps]
    lon0 = float(np.mean(lon[:, past_len - 1]))
    lat0 = float(np.mean(lat[:, past_len - 1]))
    x, y = lonlat_to_local_enu(lon, lat, lon0, lat0)
    trajectories = np.stack([x, y], axis=-1).astype(np.float32)
    past_ensemble = trajectories[:, :past_len, :]
    future_ensemble = trajectories[:, past_len:, :]
    mean_past = past_ensemble.mean(axis=0)
    vel, acc = _velocity_and_acceleration(mean_past, float(dcfg["dt"]))
    x_past = np.concatenate([mean_past, vel, acc], axis=-1).astype(np.float32)

    feature_set = str(dcfg.get("env_feature_set", "enriched"))
    current_uv = np.stack(
        [
            np.asarray(raw.get("current_u", np.zeros(total_steps)), dtype=np.float32),
            np.asarray(raw.get("current_v", np.zeros(total_steps)), dtype=np.float32),
        ],
        axis=-1,
    )
    wind_uv = np.stack(
        [
            np.asarray(raw.get("wind_u", np.zeros(total_steps)), dtype=np.float32),
            np.asarray(raw.get("wind_v", np.zeros(total_steps)), dtype=np.float32),
        ],
        axis=-1,
    )
    wave_uv = np.stack(
        [
            np.asarray(raw.get("wave_u", np.zeros(total_steps)), dtype=np.float32),
            np.asarray(raw.get("wave_v", np.zeros(total_steps)), dtype=np.float32),
        ],
        axis=-1,
    )
    env_features = build_environment_feature_matrix(
        current_uv,
        wind_uv,
        wave_uv,
        dt_seconds=float(np.asarray(raw.get("dt_seconds", dcfg["dt"])).reshape(-1)[0]),
        feature_set=feature_set,
    )
    e_past = env_features[:past_len]
    e_future = env_features[past_len:past_len + future_len]
    merged_raw = dict(case_metadata or {})
    merged_raw.update(raw)
    object_meta = _object_meta_vector(merged_raw)
    waypoints = extract_waypoints(future_ensemble, cfg.get("opendrift", {}).get("waypoint_fractions"))
    endpoints = future_ensemble[:, -1, :]
    start_position = mean_past[-1].astype(np.float32)
    probability_grids, grid_meta = build_probability_grids(future_ensemble, grid_size=int(cfg.get("evaluation", {}).get("grid_size", 64)))
    case_metadata = case_metadata or {}
    raw_forcing_source = raw.get("forcing_source", case_metadata.get("forcing_source", "unknown"))
    if isinstance(raw_forcing_source, np.ndarray):
        raw_forcing_source = raw_forcing_source.reshape(-1)[0]
    run_mode = raw.get("run_mode", case_metadata.get("run_mode", "real_opendrift"))
    if isinstance(run_mode, np.ndarray):
        run_mode = run_mode.reshape(-1)[0]
    failure_reason = raw.get("failure_reason", case_metadata.get("failure_reason", ""))
    if isinstance(failure_reason, np.ndarray):
        failure_reason = failure_reason.reshape(-1)[0]
    time_coverage_ok = raw.get("time_coverage_ok", case_metadata.get("time_coverage_ok", True))
    if isinstance(time_coverage_ok, np.ndarray):
        time_coverage_ok = bool(time_coverage_ok.reshape(-1)[0])
    reader_summary = raw.get("reader_summary_json", case_metadata.get("reader_summary", {}))
    if isinstance(reader_summary, np.ndarray):
        reader_summary = reader_summary.reshape(-1)[0]
    if isinstance(reader_summary, str):
        try:
            reader_summary = json.loads(reader_summary)
        except json.JSONDecodeError:
            reader_summary = {"raw": reader_summary}

    metadata = {
        "case_id": str(case_id),
        "origin_lon": lon0,
        "origin_lat": lat0,
        "forcing_source": str(raw_forcing_source),
        "run_mode": str(run_mode),
        "failure_reason": str(failure_reason or ""),
        "time_coverage_ok": bool(time_coverage_ok),
        "reader_summary": reader_summary,
        "object_category": str(merged_raw.get("object_category", "unknown")),
        "dt_seconds": float(np.asarray(raw.get("dt_seconds", dcfg["dt"])).reshape(-1)[0]),
        "grid_metadata": grid_meta,
    }

    return {
        "x_past": x_past,
        "e_past": e_past.astype(np.float32),
        "e_future": e_future.astype(np.float32),
        "object_meta": object_meta,
        "reference_trajectories": future_ensemble.astype(np.float32),
        "reference_endpoints": endpoints.astype(np.float32),
        "reference_waypoints": waypoints.astype(np.float32),
        "start_positions": start_position,
        "case_ids": str(case_id),
        "metadata_json": json.dumps(metadata),
        "lonlat_trajectories": np.stack([lon[:, past_len:past_len + future_len], lat[:, past_len:past_len + future_len]], axis=-1).astype(np.float32),
        "probability_grids": probability_grids.astype(np.float32),
        # Compatibility target for the existing model posterior branch.
        "x_future": future_ensemble.mean(axis=0).astype(np.float32),
    }


def _empty_like_case(example: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in example.items():
        if isinstance(value, str):
            payload[key] = np.asarray([], dtype=f"<U{max(1, len(value))}")
        else:
            payload[key] = np.empty((0, *value.shape), dtype=value.dtype)
    return payload


def _stack_cases(cases: list[dict[str, Any]], template_case: dict[str, Any] | None = None) -> dict[str, Any]:
    if not cases:
        if template_case is None:
            raise ValueError("Cannot stack an empty case list without a template case.")
        return _empty_like_case(template_case)
    keys = cases[0].keys()
    payload: dict[str, Any] = {}
    for key in keys:
        values = [case[key] for case in cases]
        if isinstance(values[0], str):
            payload[key] = np.asarray(values, dtype=f"<U{max(len(v) for v in values)}")
        else:
            payload[key] = np.stack(values, axis=0)
    return payload


def split_case_records(case_records: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Split by case, never by individual trajectory member."""
    seed = int(cfg.get("seed", 42))
    rng = np.random.default_rng(seed)
    order = np.arange(len(case_records))
    rng.shuffle(order)
    cases = [case_records[i] for i in order]
    dcfg = cfg["data"]
    if all(key in dcfg for key in ("num_train", "num_val", "num_test")):
        n_train = int(dcfg["num_train"])
        n_val = int(dcfg["num_val"])
        n_test = int(dcfg["num_test"])
    else:
        total = len(cases)
        n_train = int(round(total * 0.7))
        n_val = int(round(total * 0.15))
        n_test = total - n_train - n_val
    split = {
        "train": cases[:n_train],
        "val": cases[n_train:n_train + n_val],
        "test": cases[n_train + n_val:n_train + n_val + n_test],
    }
    ids = {name: {case["case_ids"] for case in payload} for name, payload in split.items()}
    if ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"]:
        raise ValueError("Case-id overlap detected across train/val/test splits.")
    return split


def save_split_npz(split_cases: list[dict[str, Any]], path: str | Path, template_case: dict[str, Any] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _stack_cases(split_cases, template_case=template_case)
    np.savez_compressed(path, **payload)
    return path


def _load_case_metadata(raw_dir: Path) -> dict[str, dict[str, Any]]:
    meta_path = raw_dir / "metadata.json"
    if not meta_path.exists():
        return {}
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    cases = payload.get("cases", [])
    return {f"case_{int(case['case_id']):05d}": case for case in cases if "case_id" in case}


def convert_raw_directory_to_splits(raw_dir: str | Path, cfg: dict[str, Any], output_root: str | Path) -> dict[str, Path]:
    """Convert a raw-case directory into train/val/test `.npz` files."""
    raw_dir = Path(raw_dir)
    paths = sorted([*raw_dir.glob("*.npz"), *raw_dir.glob("*.nc"), *raw_dir.glob("*.nc4"), *raw_dir.glob("*.netcdf")])
    if not paths:
        raise FileNotFoundError(f"No OpenDrift raw outputs found in {raw_dir}")
    case_metadata_map = _load_case_metadata(raw_dir)
    cases: list[dict[str, Any]] = []
    excluded_cases: list[dict[str, Any]] = []
    for path in paths:
        try:
            cases.append(
                convert_raw_case_to_standard(
                    load_raw_opendrift_case(path),
                    cfg,
                    case_id=path.stem,
                    case_metadata=case_metadata_map.get(path.stem, {}),
                )
            )
        except Exception as exc:
            excluded_cases.append(
                {
                    "case_id": path.stem,
                    "path": str(path),
                    "reason": str(exc),
                    "case_metadata": case_metadata_map.get(path.stem, {}),
                }
            )
    if not cases:
        raise RuntimeError(f"No valid OpenDrift cases could be converted from {raw_dir}.")
    splits = split_case_records(cases, cfg)
    out_root = Path(output_root)
    template_case = cases[0]
    saved = {name: save_split_npz(payload, out_root / f"{name}.npz", template_case=template_case) for name, payload in splits.items()}
    metadata_rows = [json.loads(case["metadata_json"]) for case in cases]
    forcing_sources = sorted({str(row.get("forcing_source", "unknown")) for row in metadata_rows})
    run_modes = sorted({str(row.get("run_mode", "unknown")) for row in metadata_rows})
    ref = np.stack([case["reference_trajectories"] for case in cases], axis=0)
    spatial_extent = {
        "xmin_m": float(ref[..., 0].min()),
        "xmax_m": float(ref[..., 0].max()),
        "ymin_m": float(ref[..., 1].min()),
        "ymax_m": float(ref[..., 1].max()),
    }
    meta = {
        "dataset_label": "OpenDrift-backed hybrid smoke" if "local_fallback" in run_modes else "OpenDrift Reference smoke",
        "reference_label": "Physics-based reference (partial real, partial fallback)" if "local_fallback" in run_modes else "OpenDrift Reference",
        "num_raw_cases": len(paths),
        "num_cases": len(cases),
        "num_real_cases": sum(1 for row in metadata_rows if row.get("run_mode") == "real_opendrift"),
        "num_fallback_cases": sum(1 for row in metadata_rows if row.get("run_mode") == "local_fallback"),
        "num_excluded_cases": len(excluded_cases),
        "train_cases": len(splits["train"]),
        "val_cases": len(splits["val"]),
        "test_cases": len(splits["test"]),
        "ensemble_size": int(cases[0]["reference_trajectories"].shape[0]),
        "future_len": int(cases[0]["reference_trajectories"].shape[1]),
        "past_len": int(cases[0]["x_past"].shape[0]),
        "forcing_sources": forcing_sources,
        "run_modes": run_modes,
        "spatial_extent": spatial_extent,
        "excluded_cases": excluded_cases,
        "raw_dir": str(raw_dir),
        "output_root": str(out_root),
    }
    (out_root / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return saved
