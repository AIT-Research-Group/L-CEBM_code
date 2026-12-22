"""Synthetic SAR drift data generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _env_field(t: np.ndarray, rng: np.random.Generator, alignment: float) -> np.ndarray:
    """Create smooth current, wind, and Stokes vectors with controlled alignment."""
    phase = rng.uniform(0, 2 * np.pi)
    current = np.stack([0.25 * np.sin(0.25 * t + phase), 0.18 * np.cos(0.18 * t + phase)], axis=-1)
    base_wind = np.stack([0.9 * np.cos(0.12 * t + phase), 0.8 * np.sin(0.11 * t + phase)], axis=-1)
    wind = alignment * current * 4.0 + (1.0 - abs(alignment)) * base_wind + 0.08 * rng.normal(size=current.shape)
    if alignment < 0:
        wind = -abs(alignment) * current * 4.0 + (1.0 - abs(alignment)) * base_wind
    stokes = 0.12 * np.stack([np.cos(0.20 * t + phase / 2), np.sin(0.17 * t + phase / 3)], axis=-1)
    return np.concatenate([current, wind, stokes], axis=-1).astype(np.float32)


def _state_from_positions(pos: np.ndarray, dt: float) -> np.ndarray:
    vel = np.gradient(pos, dt, axis=0)
    heading = np.arctan2(vel[:, 1], vel[:, 0] + 1e-8)
    return np.concatenate([pos, vel, np.sin(heading)[:, None], np.cos(heading)[:, None]], axis=-1).astype(np.float32)


def generate_split(num: int, cfg: dict[str, Any], seed: int) -> dict[str, np.ndarray]:
    """Generate one split of synthetic examples."""
    rng = np.random.default_rng(seed)
    dcfg = cfg["data"]
    past_len, future_len, dt = int(dcfg["past_len"]), int(dcfg["future_len"]), float(dcfg["dt"])
    total = past_len + future_len
    arrays: dict[str, list[Any]] = {k: [] for k in ["x_past", "x_future", "e_past", "e_future", "object_meta", "map_sdf", "scenario"]}
    for i in range(num):
        object_type = rng.integers(0, 4)
        alpha = rng.choice([0.65, 0.85, 1.05])
        beta = rng.choice([0.015, 0.03, 0.06, 0.09]) * (1.0 + 0.1 * object_type)
        gamma = rng.choice([0.08, 0.16, 0.28])
        uncertainty = rng.choice([0.02, 0.05, 0.10])
        buoyancy = rng.uniform(0.4, 1.0)
        alignment = rng.choice([-0.8, 0.0, 0.8])
        env = _env_field(np.arange(total, dtype=np.float32), rng, alignment)
        vel = alpha * env[:, 0:2] + beta * env[:, 2:4] + gamma * env[:, 4:6]
        vel += uncertainty * rng.normal(size=vel.shape)
        x0 = np.array([rng.uniform(-1500, 1500), rng.uniform(-1500, 1500)], dtype=np.float32)
        pos = x0 + np.cumsum(vel * dt, axis=0)
        # Synthetic coastline at x=-2500. Push starting scenarios into water when needed.
        if pos[:, 0].min() < -2400:
            pos[:, 0] += -2400 - pos[:, 0].min()
        state = _state_from_positions(pos, dt)
        arrays["x_past"].append(state[:past_len])
        arrays["x_future"].append(pos[past_len:])
        arrays["e_past"].append(env[:past_len])
        arrays["e_future"].append(env[past_len:])
        arrays["object_meta"].append(np.array([object_type / 3.0, beta, buoyancy, uncertainty], dtype=np.float32))
        arrays["map_sdf"].append(np.array([x0[0] + 2500.0], dtype=np.float32))
        arrays["scenario"].append(np.array([alpha, beta, gamma, uncertainty, alignment, object_type], dtype=np.float32))
    return {k: np.stack(v).astype(np.float32) for k, v in arrays.items()}


def generate_dataset(cfg: dict[str, Any], root: str | Path | None = None) -> None:
    """Generate train/val/test `.npz` files."""
    root = Path(root or cfg["data"]["root"])
    root.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 42))
    for offset, (name, key) in enumerate([("train", "num_train"), ("val", "num_val"), ("test", "num_test")]):
        split = generate_split(int(cfg["data"][key]), cfg, seed + offset)
        np.savez_compressed(root / f"{name}.npz", **split)


def ensure_dataset(cfg: dict[str, Any], root: str | Path | None = None) -> None:
    """Generate train/val/test `.npz` files only when a split is missing."""
    root = Path(root or cfg["data"]["root"])
    required = [root / f"{name}.npz" for name in ("train", "val", "test")]
    if all(path.exists() for path in required):
        return
    generate_dataset(cfg, root=root)
