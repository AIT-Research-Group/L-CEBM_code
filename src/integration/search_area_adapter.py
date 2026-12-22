"""Convert model trajectory ensembles into the SAR UI search-area contract."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from src.physics.coordinates import local_enu_to_latlon

EARTH_RADIUS_NM = 3437.74677
M_PER_NM = 1852.0


def _deg2rad(deg: float) -> float:
    return deg * math.pi / 180.0


def _rad2deg(rad: float) -> float:
    return rad * 180.0 / math.pi


def _haversine_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    d_lat = _deg2rad(lat2 - lat1)
    d_lon = _deg2rad(lon2 - lon1)
    a = math.sin(d_lat / 2.0) ** 2 + math.cos(_deg2rad(lat1)) * math.cos(_deg2rad(lat2)) * math.sin(d_lon / 2.0) ** 2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(1e-12, 1.0 - a)))
    return EARTH_RADIUS_NM * c


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1_rad = _deg2rad(lat1)
    lat2_rad = _deg2rad(lat2)
    d_lon_rad = _deg2rad(lon2 - lon1)
    y = math.sin(d_lon_rad) * math.cos(lat2_rad)
    x = math.cos(lat1_rad) * math.sin(lat2_rad) - math.sin(lat1_rad) * math.cos(lat2_rad) * math.cos(d_lon_rad)
    return (_rad2deg(math.atan2(y, x)) + 360.0) % 360.0


def _convex_hull(points: np.ndarray) -> np.ndarray:
    """Monotone chain convex hull for `[N,2]` east/north points."""
    pts = sorted((float(p[0]), float(p[1])) for p in points)
    if len(pts) <= 1:
        return np.asarray(pts, dtype=np.float64)

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _enu_to_latlon_points(points_enu: np.ndarray, origin_lat: float, origin_lon: float) -> list[dict[str, float]]:
    lat, lon = local_enu_to_latlon(points_enu[:, 0], points_enu[:, 1], origin_lat, origin_lon)
    return [{"lat": float(a), "lon": float(b)} for a, b in zip(lat, lon)]


def _hour_zero_snapshot(origin_lat: float, origin_lon: float, half_side_nm: float = 1.0) -> dict[str, Any]:
    half_side_m = half_side_nm * M_PER_NM
    square = np.asarray(
        [
            [-half_side_m, half_side_m],
            [half_side_m, half_side_m],
            [half_side_m, -half_side_m],
            [-half_side_m, -half_side_m],
        ],
        dtype=np.float64,
    )
    rect = _enu_to_latlon_points(square, origin_lat, origin_lon)
    return {
        "hour": 0,
        "elapsedHours": 0.0,
        "datum": {"lat": float(origin_lat), "lon": float(origin_lon)},
        "driftDistance": 0.0,
        "driftBearing": 0.0,
        "sigmaAlong": 0.5,
        "sigmaCross": 0.5,
        "searchContours": {
            "50": rect,
            "80": rect,
            "95": rect,
        },
        "areaNm2": {
            "50": float((2 * half_side_nm) ** 2),
            "80": float((2 * half_side_nm) ** 2),
            "95": float((2 * half_side_nm) ** 2),
        },
        "searchRectangle": rect,
        "searchEllipse": rect,
        "convexHull": rect,
        "particlePositions": [{"lat": float(origin_lat), "lon": float(origin_lon), "id": 0, "div": 1}],
    }


def _snapshot_from_points(
    points_enu: np.ndarray,
    origin_lat: float,
    origin_lon: float,
    hour: int,
    elapsed_hours: float,
    k_sigma: float = 2.0,
    min_half_side_nm: float = 1.0,
) -> dict[str, Any]:
    mean = points_enu.mean(axis=0)
    centered = points_enu - mean
    if len(points_enu) < 2:
        cov = np.eye(2, dtype=np.float64) * (0.5 * M_PER_NM) ** 2
    else:
        cov = np.cov(points_enu.T)
    eigvals, eigvecs = np.linalg.eigh(cov + 1e-6 * np.eye(2))
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    e1 = eigvecs[:, 0]
    e2 = eigvecs[:, 1]
    along = centered @ e1
    cross = centered @ e2

    sigma_along_m = float(max(0.5 * M_PER_NM, math.sqrt(max(eigvals[0], 0.0))))
    sigma_cross_m = float(max(0.5 * M_PER_NM, math.sqrt(max(eigvals[1], 0.0))))
    half_len = max(min_half_side_nm * M_PER_NM, k_sigma * sigma_along_m)
    half_wid = max(min_half_side_nm * M_PER_NM, k_sigma * sigma_cross_m)

    rect_enu = np.asarray(
        [
            mean + half_len * e1 + half_wid * e2,
            mean + half_len * e1 - half_wid * e2,
            mean - half_len * e1 - half_wid * e2,
            mean - half_len * e1 + half_wid * e2,
        ],
        dtype=np.float64,
    )
    angles = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    ellipse_enu = np.asarray([mean + math.cos(a) * half_len * e1 + math.sin(a) * half_wid * e2 for a in angles], dtype=np.float64)
    hull_enu = _convex_hull(points_enu)
    contour_scales = {
        "50": 1.177,
        "80": 1.794,
        "95": 2.447,
    }
    contour_polygons: dict[str, list[dict[str, float]]] = {}
    contour_areas: dict[str, float] = {}
    for key, scale in contour_scales.items():
        contour_enu = np.asarray(
            [mean + math.cos(a) * (scale * sigma_along_m) * e1 + math.sin(a) * (scale * sigma_cross_m) * e2 for a in angles],
            dtype=np.float64,
        )
        contour_polygons[key] = _enu_to_latlon_points(contour_enu, origin_lat, origin_lon)
        contour_areas[key] = float(math.pi * (scale * sigma_along_m / M_PER_NM) * (scale * sigma_cross_m / M_PER_NM))

    datum_lat, datum_lon = local_enu_to_latlon(np.asarray([mean[0]]), np.asarray([mean[1]]), origin_lat, origin_lon)
    datum_lat_f = float(datum_lat[0])
    datum_lon_f = float(datum_lon[0])

    particle_lat, particle_lon = local_enu_to_latlon(points_enu[:, 0], points_enu[:, 1], origin_lat, origin_lon)
    divs = np.where(cross < 0.0, -1, 1)
    particles = [
        {"lat": float(lat), "lon": float(lon), "id": int(i), "div": int(div)}
        for i, (lat, lon, div) in enumerate(zip(particle_lat, particle_lon, divs, strict=False))
    ]

    return {
        "hour": int(hour),
        "elapsedHours": float(elapsed_hours),
        "datum": {"lat": datum_lat_f, "lon": datum_lon_f},
        "driftDistance": _haversine_nm(origin_lat, origin_lon, datum_lat_f, datum_lon_f),
        "driftBearing": _bearing_deg(origin_lat, origin_lon, datum_lat_f, datum_lon_f),
        "sigmaAlong": sigma_along_m / M_PER_NM,
        "sigmaCross": sigma_cross_m / M_PER_NM,
        "searchContours": contour_polygons,
        "areaNm2": contour_areas,
        "searchRectangle": _enu_to_latlon_points(rect_enu, origin_lat, origin_lon),
        "searchEllipse": _enu_to_latlon_points(ellipse_enu, origin_lat, origin_lon),
        "convexHull": _enu_to_latlon_points(hull_enu, origin_lat, origin_lon),
        "particlePositions": particles,
    }


def _select_hourly_indices(num_steps: int, dt_seconds: float) -> list[tuple[int, float, int]]:
    total_hours = num_steps * dt_seconds / 3600.0
    duration_hours = max(1, int(math.ceil(total_hours)))
    out: list[tuple[int, float, int]] = []
    for hour in range(1, duration_hours + 1):
        target_hours = min(float(hour), total_hours)
        idx = min(num_steps - 1, max(0, int(round(target_hours * 3600.0 / dt_seconds)) - 1))
        out.append((hour, target_hours, idx))
    return out


def build_ui_search_area_payload(
    trajectories: torch.Tensor | np.ndarray,
    *,
    origin_lat: float,
    origin_lon: float,
    dt_seconds: float,
    x_last: torch.Tensor | np.ndarray | None = None,
    reference_trajectories: torch.Tensor | np.ndarray | None = None,
    reference_x_last: torch.Tensor | np.ndarray | None = None,
    target_name: str = "LB-EBM Forecast Target",
    target_name_en: str = "LB-EBM Forecast Target",
    target_description: str = "Search area derived from the model trajectory ensemble.",
) -> dict[str, Any]:
    """Build a root-UI-compatible SAR search-area payload.

    `trajectories` may be `[K,T,2]` or `[1,K,T,2]`. When `x_last` is provided,
    trajectories are shifted so the last observed point becomes the LKP origin.
    """
    arr = trajectories.detach().cpu().numpy() if isinstance(trajectories, torch.Tensor) else np.asarray(trajectories)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[-1] != 2:
        raise ValueError("trajectories must be [K,T,2] or [1,K,T,2]")

    if x_last is not None:
        ref = x_last.detach().cpu().numpy() if isinstance(x_last, torch.Tensor) else np.asarray(x_last)
        ref = ref.reshape(2)
        arr = arr - ref[None, None, :]

    reference_arr = None
    if reference_trajectories is not None:
        reference_arr = (
            reference_trajectories.detach().cpu().numpy()
            if isinstance(reference_trajectories, torch.Tensor)
            else np.asarray(reference_trajectories)
        )
        if reference_arr.ndim == 4:
            reference_arr = reference_arr[0]
        if reference_arr.ndim != 3 or reference_arr.shape[-1] != 2:
            raise ValueError("reference_trajectories must be [M,T,2] or [1,M,T,2]")
        if reference_x_last is not None:
            ref_last = (
                reference_x_last.detach().cpu().numpy()
                if isinstance(reference_x_last, torch.Tensor)
                else np.asarray(reference_x_last)
            )
            ref_last = ref_last.reshape(2)
            reference_arr = reference_arr - ref_last[None, None, :]

    results: list[dict[str, Any]] = [_hour_zero_snapshot(origin_lat, origin_lon)]
    reference_results: list[dict[str, Any]] = [_hour_zero_snapshot(origin_lat, origin_lon)] if reference_arr is not None else []
    for hour, elapsed_hours, idx in _select_hourly_indices(arr.shape[1], float(dt_seconds)):
        results.append(
            _snapshot_from_points(
                arr[:, idx, :],
                origin_lat=origin_lat,
                origin_lon=origin_lon,
                hour=hour,
                elapsed_hours=elapsed_hours,
            )
        )
        if reference_arr is not None:
            reference_results.append(
                _snapshot_from_points(
                    reference_arr[:, idx, :],
                    origin_lat=origin_lat,
                    origin_lon=origin_lon,
                    hour=hour,
                    elapsed_hours=elapsed_hours,
                )
            )
    payload = {
        "contractVersion": "sar-ui-v1",
        "source": "sar-drift-lbebm",
        "lkp": {"lat": float(origin_lat), "lon": float(origin_lon)},
        "duration": int(len(results) - 1),
        "target": {
            "name": target_name,
            "nameEn": target_name_en,
            "description": target_description,
        },
        "timeStepSeconds": float(dt_seconds),
        "resultsByHour": results,
    }
    if reference_results:
        payload["comparison"] = {
            "referenceLabel": "OpenDrift Reference",
            "modelLabel": "Transformer + L-CEBM",
            "referenceResultsByHour": reference_results,
        }
    return payload
