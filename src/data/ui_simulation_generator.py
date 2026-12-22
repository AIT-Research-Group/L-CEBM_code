"""Dataset generator that reuses the root SAR web simulation engine."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def _bearing_to_enu(speed_knots: np.ndarray, bearing_deg: np.ndarray) -> np.ndarray:
    speed_ms = speed_knots * 0.514444 / 1000.0
    theta = np.deg2rad(bearing_deg)
    east = speed_ms * np.sin(theta)
    north = speed_ms * np.cos(theta)
    return np.stack([east, north], axis=-1).astype(np.float32)


def _latlon_to_local_xy(latlon: np.ndarray, origin_lat: float, origin_lon: float) -> np.ndarray:
    lat = latlon[:, 0]
    lon = latlon[:, 1]
    north = (lat - origin_lat) * 111.32
    east = (lon - origin_lon) * 111.32 * np.cos(np.deg2rad(origin_lat))
    return np.stack([east, north], axis=-1).astype(np.float32)


def _state_from_positions(pos: np.ndarray, dt: float) -> np.ndarray:
    vel = np.gradient(pos, dt, axis=0)
    heading = np.arctan2(vel[:, 1], vel[:, 0] + 1e-8)
    return np.concatenate([pos, vel, np.sin(heading)[:, None], np.cos(heading)[:, None]], axis=-1).astype(np.float32)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _sampler_script() -> Path:
    return Path(__file__).resolve().parents[2] / "scripts" / "sample_ui_simulation_cases.js"


def _run_sampler(num_cases: int, cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    dcfg = cfg["data"]
    gcfg = cfg.get("ui_simulation", {})
    total_steps = int(dcfg["past_len"]) + int(dcfg["future_len"])
    with tempfile.NamedTemporaryFile(prefix="ui_sim_cases_", suffix=".json", delete=False) as handle:
        temp_path = Path(handle.name)
    cmd = [
        "node",
        str(_sampler_script()),
        "--repo-root",
        str(_repo_root()),
        "--output",
        str(temp_path),
        "--num-cases",
        str(num_cases),
        "--total-steps",
        str(total_steps),
        "--seed",
        str(seed),
        "--lat-min",
        str(gcfg.get("latitude_range", [8.5, 18.5])[0]),
        "--lat-max",
        str(gcfg.get("latitude_range", [8.5, 18.5])[1]),
        "--lon-min",
        str(gcfg.get("longitude_range", [106.0, 116.0])[0]),
        "--lon-max",
        str(gcfg.get("longitude_range", [106.0, 116.0])[1]),
        "--particles-min",
        str(gcfg.get("particles_range", [200, 400])[0]),
        "--particles-max",
        str(gcfg.get("particles_range", [200, 400])[1]),
    ]
    subprocess.run(cmd, check=True, cwd=str(_repo_root()))
    payload = json.loads(temp_path.read_text(encoding="utf-8"))
    temp_path.unlink(missing_ok=True)
    return payload


def generate_ui_simulation_split(num: int, cfg: dict[str, Any], seed: int) -> dict[str, np.ndarray]:
    """Generate one split by reusing the SAR UI Monte Carlo simulator."""
    payload = _run_sampler(num, cfg, seed)
    dcfg = cfg["data"]
    past_len, future_len, dt = int(dcfg["past_len"]), int(dcfg["future_len"]), float(dcfg["dt"])
    total_steps = past_len + future_len
    num_targets = max(1, int(payload.get("numTargets", 8)))

    arrays: dict[str, list[np.ndarray]] = {
        "x_past": [],
        "x_future": [],
        "e_past": [],
        "e_future": [],
        "object_meta": [],
        "map_sdf": [],
        "scenario": [],
        "lkp_latlon": [],
    }

    for case in payload["cases"]:
        history = np.asarray([[point["lat"], point["lon"]] for point in case["chosenParticle"]["history"]], dtype=np.float32)
        if history.shape[0] != total_steps:
            raise ValueError(f"Expected {total_steps} history steps, got {history.shape[0]}")
        local_xy = _latlon_to_local_xy(history, case["lkp"]["lat"], case["lkp"]["lon"])
        state = _state_from_positions(local_xy, dt)

        wind = np.asarray([[step["speed"], step["direction"]] for step in case["windForecast"]], dtype=np.float32)
        current = np.asarray([[step["speed"], step["direction"]] for step in case["currentForecast"]], dtype=np.float32)
        current_enu = _bearing_to_enu(current[:, 0], current[:, 1])
        wind_enu = _bearing_to_enu(wind[:, 0], (wind[:, 1] + 180.0) % 360.0)
        stokes = np.zeros_like(current_enu, dtype=np.float32)
        env = np.concatenate([current_enu, wind_enu, stokes], axis=-1).astype(np.float32)

        target = case["target"]
        object_meta = np.array(
            [
                case["targetIndex"] / max(1, num_targets - 1),
                float(target["multiplier"]),
                float(target["modifier"]),
                float(target["divergence"]) / 30.0,
            ],
            dtype=np.float32,
        )
        scenario = np.array(
            [
                float(case["scenarioSeed"]),
                float(case["targetIndex"]),
                float(case["lkp"]["lat"]),
                float(case["lkp"]["lon"]),
                float(case["uncertainty"]["lkpError"]),
                float(case["uncertainty"]["windSpeedError"]),
                float(case["uncertainty"]["windDirError"]),
                float(case["uncertainty"]["currentSpeedError"]),
                float(case["uncertainty"]["currentDirError"]),
                float(case["uncertainty"]["numParticles"]),
                float(case["chosenParticle"]["divergenceSign"]),
            ],
            dtype=np.float32,
        )

        arrays["x_past"].append(state[:past_len])
        arrays["x_future"].append(local_xy[past_len:])
        arrays["e_past"].append(env[:past_len])
        arrays["e_future"].append(env[past_len:])
        arrays["object_meta"].append(object_meta)
        arrays["map_sdf"].append(np.array([50.0], dtype=np.float32))
        arrays["scenario"].append(scenario)
        arrays["lkp_latlon"].append(np.array([case["lkp"]["lat"], case["lkp"]["lon"]], dtype=np.float32))

    return {key: np.stack(value).astype(np.float32) for key, value in arrays.items()}


def generate_ui_simulation_dataset(cfg: dict[str, Any], root: str | Path | None = None) -> None:
    """Generate train/val/test splits from the root SAR web simulation engine."""
    root = Path(root or cfg["data"]["root"])
    root.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 42))
    for offset, (name, key) in enumerate([("train", "num_train"), ("val", "num_val"), ("test", "num_test")]):
        split = generate_ui_simulation_split(int(cfg["data"][key]), cfg, seed + 1000 * offset)
        np.savez_compressed(root / f"{name}.npz", **split)
