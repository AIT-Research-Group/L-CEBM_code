"""Approximate local ENU coordinate utilities."""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_M = 6_371_000.0


def latlon_to_local_enu(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    """Approximate latitude/longitude to local east/north meters."""
    lat_rad = np.deg2rad(lat)
    lon_rad = np.deg2rad(lon)
    lat0_rad = np.deg2rad(lat0)
    lon0_rad = np.deg2rad(lon0)
    east = EARTH_RADIUS_M * (lon_rad - lon0_rad) * np.cos(lat0_rad)
    north = EARTH_RADIUS_M * (lat_rad - lat0_rad)
    return east, north


def local_enu_to_latlon(east: np.ndarray, north: np.ndarray, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    """Approximate local east/north meters to latitude/longitude."""
    lat0_rad = np.deg2rad(lat0)
    lat = lat0 + np.rad2deg(north / EARTH_RADIUS_M)
    lon = lon0 + np.rad2deg(east / (EARTH_RADIUS_M * np.cos(lat0_rad)))
    return lat, lon

