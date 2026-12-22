"""Lightweight coastline helpers for fallback OpenDrift datasets and figures."""

from __future__ import annotations

from typing import Any

import numpy as np


def synthetic_coastline(domain_cfg: dict[str, Any], num_points: int = 256) -> np.ndarray:
    """Create a simple coastline-like polyline inside the configured lon/lat domain."""
    lon_min = float(domain_cfg["lon_min"])
    lon_max = float(domain_cfg["lon_max"])
    lat_min = float(domain_cfg["lat_min"])
    lat_max = float(domain_cfg["lat_max"])
    lat = np.linspace(lat_min, lat_max, num_points, dtype=np.float32)
    span = lon_max - lon_min
    base = lon_min + 0.12 * span
    wiggle = 0.03 * span * np.sin(np.linspace(0.0, 3.2 * np.pi, num_points, dtype=np.float32))
    return np.stack([np.full(num_points, base, dtype=np.float32) + wiggle, lat], axis=-1)


def coarse_land_mask(extent_km: tuple[float, float, float, float], coastline_x_km: float, grid_size: int = 96) -> np.ndarray:
    """Generate a coarse land mask west of a representative coastline."""
    xmin, xmax, ymin, ymax = extent_km
    xs = np.linspace(xmin, xmax, grid_size, dtype=np.float32)
    ys = np.linspace(ymin, ymax, grid_size, dtype=np.float32)
    xx, _ = np.meshgrid(xs, ys, indexing="xy")
    return (xx <= coastline_x_km).astype(np.float32)

