"""Export the 60 OpenDrift scenarios of the L-CEBM paper, one folder per scenario.

Usage (from the project root):
    python scripts/export_scenarios.py            # writes results/scenario_index.csv
    python scripts/export_scenarios.py --folders  # also one CSV folder per scenario in results/scenarios/

Reads the raw OpenDrift output (outputs/opendrift/raw_real_materialize/case_*.nc) and the model inputs
built from it (data/opendrift_v2/{train,val,test}.npz) and writes, for each case, plain CSV files:
  observed_track.csv      steps -11..0 (3 h): ensemble-mean position, velocity, acceleration and the 13 forcing channels
  forecast_forcing.csv    steps 1..84 (21 h): the 13 forcing channels interpolated along the leeway track (model input)
  leeway_track.csv        steps 0..84: deterministic leeway track of Eq. (3)
  reference_ensemble.csv  steps 1..84 x 32 members: the OpenDrift reference ensemble (local km and lon/lat)
  metadata.json           split, object class, leeway coefficients, release and forecast times, OpenDrift settings
and scenarios/scenario_index.csv with one summary row per case.
Positions are in km in a local East-North frame centred on the last known position s0 (origin_lon, origin_lat).
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import netCDF4 as nc4
import numpy as np
import pandas as pd

H, T = 12, 84
CHANNELS = ["current_u_ms", "current_v_ms", "wind_u_ms", "wind_v_ms", "leeway_u_ms", "leeway_v_ms",
            "current_speed_ms", "wind_speed_ms", "current_dir_sin", "current_dir_cos", "wind_dir_sin",
            "wind_dir_cos", "current_wind_alignment"]
# The global attribute config_seed:object_type holds only OpenDrift's default (PIW) and is left out: the class actually
# seeded is the per-particle variable object_type (index in OpenDrift's leeway object table).
LEEWAY_CLASS = {1: "PIW-1", 7: "LIFE-RAFT-DB-10", 66: "FISHING-VESSEL-DB"}
OD_ATTRS = ["opendrift_version", "opendrift_module", "time_step_calculation", "time_step_output",
            "config_seed:jibe_probability", "config_seed:current_drift_factor", "config_drift:stokes_drift",
            "config_seed:number", "config_general:coastline_action", "config_drift:advection_scheme",
            "config_drift:wind_uncertainty", "config_drift:current_uncertainty", "time_coverage_start", "time_coverage_end"]


def iso(t: float) -> str:
    return datetime.fromtimestamp(float(t), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def plain(v):
    if isinstance(v, np.generic):
        return v.item()
    return v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folders", action="store_true", help="also write one CSV folder per scenario to results/scenarios/")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    raw = root / "outputs/opendrift/raw_real_materialize"
    sc_dir = root / "results/scenarios"
    (root / "results").mkdir(exist_ok=True)
    if args.folders:
        sc_dir.mkdir(parents=True, exist_ok=True)

    index = []
    for split in ("train", "val", "test"):
        d = np.load(root / f"data/opendrift_v2/{split}.npz")
        for i, cid in enumerate(d["case_ids"]):
            cid = str(cid)
            meta = json.loads(str(d["metadata_json"][i]))
            ds = nc4.Dataset(raw / f"{cid}.nc")
            tsec = np.asarray(ds.variables["time"][:], dtype=float)
            lon = np.asarray(ds.variables["lon"][:], dtype=float)[:, : H + T]
            lat = np.asarray(ds.variables["lat"][:], dtype=float)[:, : H + T]
            od = {a: plain(getattr(ds, a)) for a in OD_ATTRS if a in ds.ncattrs()}
            codes = np.unique(np.asarray(ds.variables["object_type"][:, 0]))
            assert codes.size == 1, f"{cid}: several object types"
            obj_code = int(codes[0])
            ds.close()
            ref = d["reference_trajectories"][i]                      # [32, 84, 2]
            # the npz reference must be the raw file's members, in the same order
            assert np.allclose(lon[:, H:].shape, ref.shape[:2])
            folder = sc_dir / cid
            if args.folders:
                folder.mkdir(exist_ok=True)

            xp, ep = d["x_past"][i], d["e_past"][i]
            obs = pd.DataFrame({"step": np.arange(-H + 1, 1), "time_utc": [iso(t) for t in tsec[:H]],
                                "east_km": xp[:, 0], "north_km": xp[:, 1], "vel_east_ms": xp[:, 2], "vel_north_ms": xp[:, 3],
                                "acc_east_1e-4ms2": xp[:, 4], "acc_north_1e-4ms2": xp[:, 5]})
            obs = pd.concat([obs, pd.DataFrame(ep, columns=CHANNELS)], axis=1)
            if args.folders:
                obs.to_csv(folder / "observed_track.csv", index=False, float_format="%.6f")

            ff = pd.DataFrame(d["e_future"][i], columns=CHANNELS)
            ff.insert(0, "time_utc", [iso(t) for t in tsec[H: H + T]])
            ff.insert(0, "step", np.arange(1, T + 1))
            if args.folders:
                ff.to_csv(folder / "forecast_forcing.csv", index=False, float_format="%.6f")

            lw = np.vstack([d["start_positions"][i][None], d["leeway_baseline"][i]])
            if args.folders:
              pd.DataFrame({"step": np.arange(0, T + 1), "time_utc": [iso(t) for t in tsec[H - 1: H + T]],
                          "east_km": lw[:, 0], "north_km": lw[:, 1]}).to_csv(folder / "leeway_track.csv", index=False, float_format="%.6f")

            m_idx, t_idx = np.meshgrid(np.arange(ref.shape[0]), np.arange(T), indexing="ij")
            if args.folders:
              pd.DataFrame({"member": m_idx.ravel(), "step": t_idx.ravel() + 1,
                          "time_utc": np.array([iso(t) for t in tsec[H: H + T]])[t_idx.ravel()],
                          "east_km": ref[..., 0].ravel(), "north_km": ref[..., 1].ravel(),
                          "lon_deg": lon[:, H:].ravel(), "lat_deg": lat[:, H:].ravel()}
                         ).to_csv(folder / "reference_ensemble.csv", index=False, float_format="%.6f")

            end = ref[:, -1]
            cen = end.mean(0)
            dist = np.linalg.norm(end - cen, axis=-1)
            row = {
                "case_id": cid, "split": split, "scenario_index_in_split": i,
                "object_category": meta["object_category"], "leeway_object_type_code": obj_code,
                "leeway_class": LEEWAY_CLASS.get(obj_code, f"code {obj_code}"),
                "release_lon_deg": float(lon[:, 0].mean()), "release_lat_deg": float(lat[:, 0].mean()),
                "release_time_utc": iso(tsec[0]), "last_known_time_utc": iso(tsec[H - 1]),
                "forecast_end_time_utc": iso(tsec[H + T - 1]),
                "origin_lon_deg": meta["origin_lon"], "origin_lat_deg": meta["origin_lat"],
                "downwind_slope_pct": meta["downwind_slope_pct"], "downwind_offset_cms": meta["downwind_offset_cms"],
                "crosswind_slope_abs_pct": meta["crosswind_slope_abs"],
                "ref_centroid_east_km": float(cen[0]), "ref_centroid_north_km": float(cen[1]),
                "ref_centroid_drift_km": float(np.linalg.norm(cen)),
                "ref_spread_S_T_km": float(np.quantile(dist, 0.8)),
                "leeway_end_to_ref_centroid_km": float(np.linalg.norm(d["leeway_baseline"][i][-1] - cen)),
            }
            index.append(row)
            if args.folders:
              json.dump({**row, "frame": "local East-North (km), origin = last known position s0",
                       "time_step_s": meta["dt_seconds"], "observed_steps": H, "forecast_steps": T,
                       "reference_members": int(ref.shape[0]), "opendrift": od,
                       "forcing_interpolation_check": meta["interp_sanity"]},
                      open(folder / "metadata.json", "w"), indent=2)
    pd.DataFrame(index).sort_values("case_id").to_csv(root / "results/scenario_index.csv", index=False, float_format="%.6f")
    print("scenarios written:", len(index))


if __name__ == "__main__":
    main()
