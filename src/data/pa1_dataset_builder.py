"""PA1 dataset builder: real forcing + deterministic leeway baseline.

Fixes defect K1 of the v10 pipeline, where the converter looked for variables named
``current_u``/``wind_u`` that OpenDrift does not write, so every forcing channel was zero.

Design (see docs/PA1_Ke_hoach_chi_tiet.md, WP1):
- Observed steps (first ``past_len`` outputs): forcing = ensemble mean of the per-particle
  OpenDrift forcing (``x_sea_water_velocity`` ... ``y_wind``). This is observed information.
- Future steps: forcing is interpolated from the forcing files along a *deterministic,
  closed-loop leeway baseline* integrated from the last observed centroid. Reference
  trajectories are never used to build future inputs (no target leakage).
- Lengths are stored in **km** (ENU frame centred on the last observed centroid).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

from src.data.opendrift_converter import build_probability_grids, extract_waypoints, lonlat_to_local_enu

EARTH_RADIUS_M = 6_371_000.0
CATEGORY_INDEX = {"person-in-water": 0, "life-raft": 1, "debris": 2}


class ForcingField:
    """Linear (time, lat, lon) interpolation of a 2-D vector field; NaN (land) -> 0."""

    def __init__(self, path: str | Path, u_name: str, v_name: str) -> None:
        ds = xr.open_dataset(path)
        rename = {}
        for a, b in (("valid_time", "time"), ("latitude", "lat"), ("longitude", "lon")):
            if a in ds.dims or a in ds.coords:
                rename[a] = b
        if "time" in ds.dims and "valid_time" in ds.dims:
            ds = ds.isel(time=0, drop=True)
        ds = ds.rename(rename)
        u, v = ds[u_name], ds[v_name]
        for extra in [d for d in u.dims if d not in ("time", "lat", "lon")]:
            u, v = u.isel({extra: 0}), v.isel({extra: 0})
        u, v = u.transpose("time", "lat", "lon"), v.transpose("time", "lat", "lon")
        lat = ds["lat"].values.astype(float)
        order = np.argsort(lat)
        t = (ds["time"].values.astype("datetime64[s]").astype(np.int64)).astype(float)
        self.t_range = (t.min(), t.max())
        grid = (t, lat[order], ds["lon"].values.astype(float))
        uu = np.nan_to_num(u.values[:, order, :].astype(float), nan=0.0)
        vv = np.nan_to_num(v.values[:, order, :].astype(float), nan=0.0)
        self.fu = RegularGridInterpolator(grid, uu, bounds_error=False, fill_value=None)
        self.fv = RegularGridInterpolator(grid, vv, bounds_error=False, fill_value=None)

    def __call__(self, t_sec: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        pts = np.stack(np.broadcast_arrays(t_sec, lat, lon), axis=-1)
        return np.stack([self.fu(pts), self.fv(pts)], axis=-1)


def leeway_velocity(current: np.ndarray, wind: np.ndarray, downwind_slope_pct: float, downwind_offset_cms: float) -> np.ndarray:
    """Deterministic leeway drift velocity (m/s): current + downwind leeway.

    Crosswind leeway is omitted because its sign alternates (jibing) and averages out.
    """
    speed = np.linalg.norm(wind, axis=-1, keepdims=True)
    unit = wind / np.maximum(speed, 1e-6)
    leeway = (downwind_slope_pct / 100.0 * speed + downwind_offset_cms / 100.0) * unit
    return current + leeway


def integrate_leeway_baseline(
    current: ForcingField,
    wind: ForcingField,
    lon0: float,
    lat0: float,
    t_out: np.ndarray,
    downwind_slope_pct: float,
    downwind_offset_cms: float,
    substep_s: float = 300.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Closed-loop Euler integration from (lon0, lat0) at t_out[0].

    Returns lon, lat, current, wind at the output times t_out[1:].
    """
    lon, lat, t = float(lon0), float(lat0), float(t_out[0])
    lons, lats, curs, winds = [], [], [], []
    for t_next in t_out[1:]:
        while t < t_next - 1e-6:
            dt = min(substep_s, t_next - t)
            c = current(np.array(t), np.array(lat), np.array(lon)).reshape(2)
            w = wind(np.array(t), np.array(lat), np.array(lon)).reshape(2)
            vel = leeway_velocity(c, w, downwind_slope_pct, downwind_offset_cms)
            lat += np.degrees(vel[1] * dt / EARTH_RADIUS_M)
            lon += np.degrees(vel[0] * dt / (EARTH_RADIUS_M * np.cos(np.radians(lat))))
            t += dt
        lons.append(lon)
        lats.append(lat)
        curs.append(current(np.array(t), np.array(lat), np.array(lon)).reshape(2))
        winds.append(wind(np.array(t), np.array(lat), np.array(lon)).reshape(2))
    return np.array(lons), np.array(lats), np.array(curs), np.array(winds)


def forcing_features(current: np.ndarray, wind: np.ndarray, downwind_slope_pct: float, downwind_offset_cms: float) -> np.ndarray:
    """13 channels: current u,v | wind u,v | leeway velocity u,v | |c|,|w| | sin/cos(c), sin/cos(w) | cos(angle c,w)."""
    v_l = leeway_velocity(current, wind, downwind_slope_pct, downwind_offset_cms)
    cs = np.linalg.norm(current, axis=-1)
    ws = np.linalg.norm(wind, axis=-1)
    ca = np.arctan2(current[..., 1], current[..., 0])
    wa = np.arctan2(wind[..., 1], wind[..., 0])
    align = np.cos(ca - wa)
    return np.concatenate(
        [current, wind, v_l, cs[..., None], ws[..., None], np.sin(ca)[..., None], np.cos(ca)[..., None], np.sin(wa)[..., None], np.cos(wa)[..., None], align[..., None]],
        axis=-1,
    ).astype(np.float32)


def _var(ds: xr.Dataset, name: str) -> np.ndarray:
    return np.asarray(ds[name].values, dtype=np.float64)


def build_case(nc_path: Path, meta: dict[str, Any], current: ForcingField, wind: ForcingField, past_len: int, future_len: int, grid_size: int) -> dict[str, Any]:
    ds = xr.open_dataset(nc_path, decode_times=False)
    total = past_len + future_len
    lon, lat = _var(ds, "lon")[:, :total], _var(ds, "lat")[:, :total]
    if np.isnan(lon).any():
        raise ValueError(f"{nc_path.name}: deactivated particles inside the horizon")
    t = _var(ds, "time")[:total]  # seconds since 1970-01-01
    required = ("x_sea_water_velocity", "y_sea_water_velocity", "x_wind", "y_wind")
    missing = [v for v in required if v not in ds.data_vars]
    if missing:
        raise KeyError(f"{nc_path.name}: missing forcing variables {missing}")
    cur_p = np.stack([_var(ds, "x_sea_water_velocity"), _var(ds, "y_sea_water_velocity")], -1)[:, :total]
    wind_p = np.stack([_var(ds, "x_wind"), _var(ds, "y_wind")], -1)[:, :total]
    a_d = float(np.nanmedian(_var(ds, "downwind_slope")))
    b_d = float(np.nanmedian(_var(ds, "downwind_offset")))
    a_c = float(np.nanmedian(np.abs(_var(ds, "crosswind_slope"))))

    lon0, lat0 = float(lon[:, past_len - 1].mean()), float(lat[:, past_len - 1].mean())
    x, y = lonlat_to_local_enu(lon, lat, lon0, lat0)
    traj_km = np.stack([x, y], -1).astype(np.float64) / 1000.0
    past, future = traj_km[:, :past_len], traj_km[:, past_len:]
    mean_past = past.mean(0)
    dt = float(t[1] - t[0])
    vel = np.gradient(mean_past * 1000.0, dt, axis=0)          # m/s
    acc = np.gradient(vel, dt, axis=0) * 1e4                     # 1e-4 m/s^2
    x_past = np.concatenate([mean_past, vel, acc], -1).astype(np.float32)

    e_past = forcing_features(cur_p[:, :past_len].mean(0), wind_p[:, :past_len].mean(0), a_d, b_d)
    b_lon, b_lat, b_cur, b_wind = integrate_leeway_baseline(current, wind, lon0, lat0, t[past_len - 1 : total], a_d, b_d)
    bx, by = lonlat_to_local_enu(b_lon, b_lat, lon0, lat0)
    baseline_km = (np.stack([bx, by], -1) / 1000.0).astype(np.float32)
    e_future = forcing_features(b_cur, b_wind, a_d, b_d)

    category = str(meta.get("object_category", "person-in-water"))
    object_meta = np.array([CATEGORY_INDEX.get(category, 3) / 3.0, a_d / 100.0, b_d / 100.0, a_c / 100.0], dtype=np.float32)
    grids, grid_meta = build_probability_grids(future.astype(np.float32), grid_size=grid_size)
    # sanity: our interpolation vs OpenDrift's own per-particle forcing at member positions
    chk_c = current(t[None, :total], lat, lon)
    chk_w = wind(t[None, :total], lat, lon)
    sanity = {
        "current_rmse_ms": float(np.sqrt(np.mean((chk_c - cur_p) ** 2))),
        "current_std_ms": float(cur_p.std()),
        "wind_rmse_ms": float(np.sqrt(np.mean((chk_w - wind_p) ** 2))),
        "wind_std_ms": float(wind_p.std()),
    }
    metadata = {
        "case_id": nc_path.stem, "origin_lon": lon0, "origin_lat": lat0, "object_category": category,
        "downwind_slope_pct": a_d, "downwind_offset_cms": b_d, "crosswind_slope_abs": a_c,
        "dt_seconds": dt, "length_unit": "km", "grid_metadata": grid_meta, "interp_sanity": sanity,
        "future_forcing": "interpolated along deterministic closed-loop leeway baseline (no reference leakage)",
    }
    return {
        "x_past": x_past,
        "e_past": e_past,
        "e_future": e_future,
        "object_meta": object_meta,
        "reference_trajectories": future.astype(np.float32),
        "reference_endpoints": future[:, -1].astype(np.float32),
        "reference_waypoints": extract_waypoints(future.astype(np.float32)).astype(np.float32),
        "start_positions": mean_past[-1].astype(np.float32),
        "case_ids": nc_path.stem,
        "metadata_json": json.dumps(metadata),
        "probability_grids": grids.astype(np.float32),
        "x_future": future.mean(0).astype(np.float32),
        "leeway_baseline": baseline_km,
    }


def build_pa1_dataset(raw_dir: str | Path, forcing_dir: str | Path, split_case_ids: dict[str, list[str]], out_dir: str | Path,
                      past_len: int = 12, future_len: int = 84, grid_size: int = 64) -> dict[str, Any]:
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_map = {}
    meta_file = raw_dir / "metadata.json"
    if meta_file.exists():
        for row in json.loads(meta_file.read_text(encoding="utf-8")).get("cases", []):
            if row.get("path"):
                meta_map[Path(str(row["path"]).replace("\\", "/")).stem] = row
    current = ForcingField(Path(forcing_dir) / "current.nc", "water_u", "water_v")
    wind = ForcingField(Path(forcing_dir) / "wind.nc", "u10", "v10")
    summary: dict[str, Any] = {"splits": {}, "length_unit": "km", "env_channels": [
        "current_u", "current_v", "wind_u", "wind_v", "leeway_u", "leeway_v", "current_speed", "wind_speed",
        "current_sin", "current_cos", "wind_sin", "wind_cos", "current_wind_alignment"]}
    for split, ids in split_case_ids.items():
        cases = [build_case(raw_dir / f"{cid}.nc", meta_map.get(cid, {}), current, wind, past_len, future_len, grid_size) for cid in ids]
        payload = {k: np.stack([c[k] for c in cases]) if not isinstance(cases[0][k], str) else np.asarray([c[k] for c in cases]) for k in cases[0]}
        np.savez_compressed(out_dir / f"{split}.npz", **payload)
        summary["splits"][split] = ids
    summary.update({"dataset_label": "OpenDrift Reference (PA1, real forcing)", "reference_label": "OpenDrift Reference",
                    "num_cases": sum(len(v) for v in split_case_ids.values()), "num_real_cases": sum(len(v) for v in split_case_ids.values()),
                    "num_fallback_cases": 0, "past_len": past_len, "future_len": future_len, "ensemble_size": 32})
    (out_dir / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
