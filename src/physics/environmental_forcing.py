"""Environmental forcing helpers for OpenDrift and synthetic fallbacks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class SyntheticForcingSeries:
    """Simple container for synthetic forcing time series."""

    current_u: np.ndarray
    current_v: np.ndarray
    wind_u: np.ndarray
    wind_v: np.ndarray
    wave_u: np.ndarray
    wave_v: np.ndarray
    forcing_source: str

    def as_feature_matrix(self) -> np.ndarray:
        current_uv = np.stack([self.current_u, self.current_v], axis=-1)
        wind_uv = np.stack([self.wind_u, self.wind_v], axis=-1)
        wave_uv = np.stack([self.wave_u, self.wave_v], axis=-1)
        return build_environment_feature_matrix(current_uv, wind_uv, wave_uv).astype(np.float32)


def _speed_and_direction_components(vectors_uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    speed = np.linalg.norm(vectors_uv, axis=-1)
    angle = np.arctan2(vectors_uv[..., 1], vectors_uv[..., 0] + 1e-8)
    return speed.astype(np.float32), np.sin(angle).astype(np.float32), np.cos(angle).astype(np.float32)


def _alignment(a_uv: np.ndarray, b_uv: np.ndarray) -> np.ndarray:
    numer = np.sum(a_uv * b_uv, axis=-1)
    denom = np.linalg.norm(a_uv, axis=-1) * np.linalg.norm(b_uv, axis=-1) + 1e-8
    return (numer / denom).astype(np.float32)


def _shear_magnitude(vectors_uv: np.ndarray, dt_seconds: float) -> np.ndarray:
    if vectors_uv.shape[0] < 2:
        return np.zeros(vectors_uv.shape[0], dtype=np.float32)
    grad = np.gradient(vectors_uv, dt_seconds, axis=0)
    return np.linalg.norm(grad, axis=-1).astype(np.float32)


def build_environment_feature_matrix(
    current_uv: np.ndarray,
    wind_uv: np.ndarray,
    wave_uv: np.ndarray,
    dt_seconds: float = 1.0,
    feature_set: str = "enriched",
) -> np.ndarray:
    """Build enriched environmental features while preserving the first 6 base channels.

    Layout:
    - 0:2 current (u, v)
    - 2:4 wind (u, v)
    - 4:6 wave/stokes (u, v)
    - 6:9 speeds for current, wind, wave
    - 9:15 direction encodings sin/cos for current, wind, wave
    - 15:17 alignment terms for current-wind and wind-wave
    - 17:20 temporal shear magnitudes for current, wind, wave
    """
    current_uv = np.asarray(current_uv, dtype=np.float32)
    wind_uv = np.asarray(wind_uv, dtype=np.float32)
    wave_uv = np.asarray(wave_uv, dtype=np.float32)
    base = np.concatenate([current_uv, wind_uv, wave_uv], axis=-1).astype(np.float32)
    if feature_set == "base_uv":
        return base
    current_speed, current_sin, current_cos = _speed_and_direction_components(current_uv)
    wind_speed, wind_sin, wind_cos = _speed_and_direction_components(wind_uv)
    wave_speed, wave_sin, wave_cos = _speed_and_direction_components(wave_uv)
    current_wind_alignment = _alignment(current_uv, wind_uv)
    wind_wave_alignment = _alignment(wind_uv, wave_uv)
    current_shear = _shear_magnitude(current_uv, dt_seconds)
    wind_shear = _shear_magnitude(wind_uv, dt_seconds)
    wave_shear = _shear_magnitude(wave_uv, dt_seconds)
    if feature_set != "enriched":
        raise ValueError(f"Unsupported environment feature_set '{feature_set}'. Expected 'base_uv' or 'enriched'.")
    return np.concatenate(
        [
            base,
            current_speed[:, None],
            wind_speed[:, None],
            wave_speed[:, None],
            current_sin[:, None],
            current_cos[:, None],
            wind_sin[:, None],
            wind_cos[:, None],
            wave_sin[:, None],
            wave_cos[:, None],
            current_wind_alignment[:, None],
            wind_wave_alignment[:, None],
            current_shear[:, None],
            wind_shear[:, None],
            wave_shear[:, None],
        ],
        axis=-1,
    ).astype(np.float32)


def synthetic_forcing_series(
    num_steps: int,
    dt_seconds: float,
    rng: np.random.Generator,
    case_index: int = 0,
    metadata: dict[str, Any] | None = None,
) -> SyntheticForcingSeries:
    """Generate smooth, bounded forcing for fallback OpenDrift-like simulations."""
    t = np.arange(num_steps, dtype=np.float32) * float(dt_seconds)
    phase = 0.15 * float(case_index)
    current_speed = 0.28 + 0.08 * np.sin(2.0 * np.pi * t / (10.0 * 3600.0) + phase)
    current_dir = 0.65 + 0.5 * np.sin(2.0 * np.pi * t / (18.0 * 3600.0) + 0.7 * phase)
    wind_speed = 4.2 + 1.5 * np.cos(2.0 * np.pi * t / (7.5 * 3600.0) + 1.2 * phase)
    wind_dir = 1.4 + 0.9 * np.cos(2.0 * np.pi * t / (12.0 * 3600.0) + 0.3 * phase)
    wave_speed = 0.12 + 0.03 * np.sin(2.0 * np.pi * t / (6.0 * 3600.0) + 0.5 * phase)
    wave_dir = wind_dir + 0.2

    current_u = current_speed * np.cos(current_dir) + rng.normal(scale=0.015, size=num_steps)
    current_v = current_speed * np.sin(current_dir) + rng.normal(scale=0.015, size=num_steps)
    wind_u = wind_speed * np.cos(wind_dir) + rng.normal(scale=0.12, size=num_steps)
    wind_v = wind_speed * np.sin(wind_dir) + rng.normal(scale=0.12, size=num_steps)
    wave_u = wave_speed * np.cos(wave_dir) + rng.normal(scale=0.01, size=num_steps)
    wave_v = wave_speed * np.sin(wave_dir) + rng.normal(scale=0.01, size=num_steps)

    forcing_source = "synthetic_fallback"
    if metadata is not None:
        metadata["forcing_source"] = forcing_source
    return SyntheticForcingSeries(
        current_u=current_u.astype(np.float32),
        current_v=current_v.astype(np.float32),
        wind_u=wind_u.astype(np.float32),
        wind_v=wind_v.astype(np.float32),
        wave_u=wave_u.astype(np.float32),
        wave_v=wave_v.astype(np.float32),
        forcing_source=forcing_source,
    )
