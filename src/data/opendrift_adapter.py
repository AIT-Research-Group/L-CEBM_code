"""Optional OpenDrift adapter plus synthetic fallback generation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.physics.coastline_utils import synthetic_coastline
from src.physics.environmental_forcing import synthetic_forcing_series
from src.utils.config import ensure_dir

try:  # Optional dependency when working with NetCDF forcing files.
    import xarray as xr
except ImportError:  # pragma: no cover - optional dependency
    xr = None

try:  # Optional dependency by design.
    import opendrift  # type: ignore
except ImportError:  # pragma: no cover - depends on local environment
    opendrift = None


@dataclass
class CaseConfig:
    case_id: int
    lon: float
    lat: float
    start_time: datetime
    ensemble_size: int
    object_category: str
    initial_position_uncertainty_m: float
    initial_time_uncertainty_minutes: float
    leeway_beta: float


class OpenDriftLeewayRunner:
    """Generate OpenDrift Leeway raw cases or clearly labeled fallback cases."""

    _OBJECT_CATEGORY_ALIASES: dict[str, tuple[str, ...]] = {
        "person-in-water": ("PIW-1", "person-in-water", "person in water"),
        "life-raft": ("LIFE-RAFT-DB-10", "life-raft", "life raft"),
        "debris": ("FISHING-VESSEL-DB", "fishing vessel debris", "debris"),
    }

    def __init__(self, config: dict[str, Any]) -> None:
        self.cfg = config
        self.ocfg = config["opendrift"]
        self._project_root = Path(__file__).resolve().parents[2]
        self.output_dir = ensure_dir(self.ocfg["output_dir"])
        self._normalized_dir = ensure_dir(self.output_dir / "_normalized")
        self._metadata: dict[str, Any] = {
            "runner": "OpenDriftLeewayRunner",
            "opendrift_installed": bool(opendrift is not None),
            "forcing_source": None,
            "cases": [],
        }

    def _resolve_forcing_path(self, forcing_path: str | None) -> Path | None:
        if not forcing_path:
            return None
        candidate = Path(forcing_path)
        if candidate.is_absolute():
            return candidate
        if candidate.exists():
            return candidate
        project_candidate = self._project_root / candidate
        if project_candidate.exists():
            return project_candidate
        return candidate

    def check_dependencies(self) -> None:
        if opendrift is None and not bool(self.ocfg.get("forcing", {}).get("allow_synthetic_fallback", False)):
            raise RuntimeError(
                "OpenDrift is not installed. Please install OpenDrift or provide pre-generated OpenDrift output files."
            )

    def build_model(self) -> Any:
        if opendrift is None:
            return None
        try:
            from opendrift.models.leeway import Leeway  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on installed version
            raise RuntimeError(f"Failed to import OpenDrift Leeway model: {exc}") from exc
        return Leeway(loglevel=20)

    def _resolve_object_type(self, model: Any, object_category: str) -> Any:
        if model is None or not hasattr(model, "leewayprop"):
            return object_category
        raw_props = getattr(model, "leewayprop", {})
        if not isinstance(raw_props, dict):
            return object_category

        normalized = object_category.strip().lower()
        if normalized.isdigit():
            numeric_id = int(normalized)
            if numeric_id in raw_props:
                return numeric_id

        aliases = self._OBJECT_CATEGORY_ALIASES.get(normalized, (object_category,))
        alias_set = {alias.strip().lower() for alias in aliases}

        for key, value in raw_props.items():
            candidates = {
                str(key).strip().lower(),
                str(value.get("OBJKEY", "")).strip().lower(),
                str(value.get("Description", "")).strip().lower(),
            }
            if candidates & alias_set:
                return key

        available = []
        for key, value in list(raw_props.items())[:10]:
            label = value.get("OBJKEY") or value.get("Description") or str(key)
            available.append(f"{key}:{label}")
        raise RuntimeError(
            f"Unsupported OpenDrift object_category '{object_category}'. "
            f"Available examples: {', '.join(available)}"
        )

    def _file_time_summary(self, forcing_path: str | None, *, required_start: datetime, required_end: datetime) -> dict[str, Any]:
        resolved_path = self._resolve_forcing_path(forcing_path)
        summary: dict[str, Any] = {
            "path": str(resolved_path) if resolved_path is not None else forcing_path,
            "exists": False,
            "time_coord": None,
            "time_start": None,
            "time_end": None,
            "covers_requested": False,
            "variables": [],
        }
        if resolved_path is None:
            return summary
        path = resolved_path
        summary["exists"] = path.exists()
        if not path.exists():
            return summary
        if xr is None:
            return summary
        try:
            ds = xr.open_dataset(path)
        except Exception as exc:
            summary["error"] = str(exc)
            return summary

        time_coord = None
        for candidate in ("time", "valid_time"):
            if candidate in ds.coords or candidate in ds.dims:
                time_coord = candidate
                break
        summary["time_coord"] = time_coord
        summary["variables"] = sorted(str(name) for name in ds.data_vars)
        if time_coord is None:
            return summary
        values = np.asarray(ds[time_coord].values).reshape(-1)
        if values.size == 0:
            return summary
        start = np.datetime64(values.min()).astype("datetime64[s]").astype(str)
        end = np.datetime64(values.max()).astype("datetime64[s]").astype(str)
        summary["time_start"] = start
        summary["time_end"] = end
        start_dt = datetime.fromisoformat(start.replace("Z", ""))
        end_dt = datetime.fromisoformat(end.replace("Z", ""))
        summary["covers_requested"] = bool(start_dt <= required_start and end_dt >= required_end)
        return summary

    def _normalize_wind_file(self, wind_file: str | Path | None, *, case_id: int | None = None) -> str | None:
        if not wind_file:
            return wind_file
        source = self._resolve_forcing_path(wind_file)
        if source is None:
            return wind_file
        if not source.exists():
            return str(source)
        try:
            import xarray as xr
        except Exception:
            return str(source)

        suffix = f"_case_{case_id:05d}" if case_id is not None else ""
        normalized = self._normalized_dir / f"{source.stem}{suffix}_opendrift.nc"
        if normalized.exists() and normalized.stat().st_mtime >= source.stat().st_mtime:
            return str(normalized)

        with xr.open_dataset(source) as opened:
            ds = opened.load()
        if "time" in ds.dims and int(ds.sizes.get("time", 0)) == 1:
            ds = ds.squeeze("time", drop=True)
        rename_map: dict[str, str] = {}
        if "valid_time" in ds.coords or "valid_time" in ds.dims:
            rename_map["valid_time"] = "time"
        if "latitude" in ds.coords or "latitude" in ds.dims:
            rename_map["latitude"] = "lat"
        if "longitude" in ds.coords or "longitude" in ds.dims:
            rename_map["longitude"] = "lon"
        if rename_map:
            ds = ds.rename(rename_map)

        if "x_wind" not in ds.data_vars and "u10" in ds.data_vars:
            ds["x_wind"] = ds["u10"]
        if "y_wind" not in ds.data_vars and "v10" in ds.data_vars:
            ds["y_wind"] = ds["v10"]
        if "x_wind" in ds.data_vars:
            ds["x_wind"].attrs["standard_name"] = "x_wind"
        if "y_wind" in ds.data_vars:
            ds["y_wind"].attrs["standard_name"] = "y_wind"
        ds.to_netcdf(normalized)
        return str(normalized)

    def add_environmental_readers(self, model: Any, case_config: CaseConfig) -> tuple[Any, str, dict[str, Any], bool]:
        forcing = self.ocfg.get("forcing", {})
        current_file = self._resolve_forcing_path(forcing.get("current_file"))
        wind_file = self._resolve_forcing_path(forcing.get("wind_file"))
        wave_file = self._resolve_forcing_path(forcing.get("wave_file"))
        normalized_wind = self._normalize_wind_file(wind_file, case_id=case_config.case_id)
        required_hours = ((int(self.cfg["data"]["past_len"]) + int(self.cfg["data"]["future_len"]) - 1) * int(self.ocfg["output_interval_seconds"])) / 3600.0
        required_end = case_config.start_time + timedelta(hours=max(float(self.ocfg["forecast_horizon_hours"]), required_hours))
        reader_summary = {
            "current": self._file_time_summary(str(current_file) if current_file is not None else None, required_start=case_config.start_time, required_end=required_end),
            "wind": self._file_time_summary(normalized_wind, required_start=case_config.start_time, required_end=required_end),
            "wave": self._file_time_summary(str(wave_file) if wave_file is not None else None, required_start=case_config.start_time, required_end=required_end),
        }
        time_coverage_ok = bool(reader_summary["current"]["covers_requested"] and reader_summary["wind"]["covers_requested"])
        readers_added = []
        if model is None:
            return model, "synthetic_fallback", reader_summary, time_coverage_ok
        # TODO: OpenDrift reader wiring depends on the exact local forcing file formats.
        try:  # pragma: no cover - version and file dependent
            from opendrift.readers import reader_netCDF_CF_generic  # type: ignore
        except Exception:
            reader_netCDF_CF_generic = None

        if reader_netCDF_CF_generic is not None:
            reader_specs = (
                ("current", str(current_file) if current_file is not None else None, True),
                ("wind", normalized_wind, True),
                ("wave", str(wave_file) if wave_file is not None else None, False),
            )
            for reader_name, forcing_path, required in reader_specs:
                if not forcing_path:
                    continue
                try:
                    reader = reader_netCDF_CF_generic.Reader(str(forcing_path))
                    model.add_reader(reader)
                    readers_added.append(str(forcing_path))
                except Exception as exc:
                    reader_summary[reader_name]["reader_error"] = str(exc)
                    if required:
                        readers_added.clear()
                        break
        if readers_added and len(readers_added) >= 2:
            return model, "local_environment_files", reader_summary, time_coverage_ok
        if forcing.get("allow_synthetic_fallback", False):
            return None, "synthetic_fallback", reader_summary, time_coverage_ok
        raise RuntimeError(
            "OpenDrift readers could not be configured from the provided forcing files. "
            "Provide compatible local files or enable synthetic fallback explicitly."
        )

    def _load_current_validity_mask(self) -> dict[str, Any] | None:
        """Load a boolean ocean mask from the current forcing file.

        Returns a dict with `lon` [W], `lat` [H] and `valid` [H, W] (True where the
        surface current is finite at every time step), or None when unavailable.
        """
        if getattr(self, "_current_mask_cache", None) is not None:
            return self._current_mask_cache
        forcing = self.ocfg.get("forcing", {})
        current_file = self._resolve_forcing_path(forcing.get("current_file"))
        if current_file is None or not current_file.exists() or xr is None:
            return None
        try:
            with xr.open_dataset(current_file) as opened:
                ds = opened.load()
        except Exception:
            return None
        lon_name = next((name for name in ("lon", "longitude", "x") if name in ds.coords), None)
        lat_name = next((name for name in ("lat", "latitude", "y") if name in ds.coords), None)
        var_name = next((name for name in ("water_u", "x_sea_water_velocity", "u", "uo") if name in ds.data_vars), None)
        if lon_name is None or lat_name is None or var_name is None:
            return None
        field = ds[var_name]
        # Reduce to [lat, lon]: take the surface layer and require validity across all time steps.
        for dim in list(field.dims):
            if dim in (lat_name, lon_name, "time"):
                continue
            field = field.isel({dim: 0})
        valid = np.isfinite(field.values)
        if "time" in field.dims:
            valid = valid.all(axis=field.dims.index("time"))
        if field.dims.index(lat_name) > field.dims.index(lon_name):
            valid = valid.T
        self._current_mask_cache = {
            "lon": np.asarray(ds[lon_name].values, dtype=float).reshape(-1),
            "lat": np.asarray(ds[lat_name].values, dtype=float).reshape(-1),
            "valid": np.asarray(valid, dtype=bool),
        }
        return self._current_mask_cache

    def _seed_location_is_valid(self, lon: float, lat: float, mask: dict[str, Any], margin_cells: int) -> bool:
        """True when the nearest grid cell and its `margin_cells` neighbourhood all hold valid current data."""
        lon_axis, lat_axis, valid = mask["lon"], mask["lat"], mask["valid"]
        if not (lon_axis.min() <= lon <= lon_axis.max() and lat_axis.min() <= lat <= lat_axis.max()):
            return False
        j = int(np.argmin(np.abs(lon_axis - lon)))
        i = int(np.argmin(np.abs(lat_axis - lat)))
        i0, i1 = i - margin_cells, i + margin_cells + 1
        j0, j1 = j - margin_cells, j + margin_cells + 1
        if i0 < 0 or j0 < 0 or i1 > valid.shape[0] or j1 > valid.shape[1]:
            return False
        return bool(valid[i0:i1, j0:j1].all())

    def _case_configs(self) -> list[CaseConfig]:
        icfg = self.ocfg["initial_conditions"]
        dcfg = self.ocfg["domain"]
        obj_cfg = self.ocfg["object"]
        seed = int(self.cfg.get("seed", 42))
        rng = np.random.default_rng(seed)
        require_valid_current = bool(dcfg.get("require_valid_current", False))
        margin_cells = int(dcfg.get("valid_current_margin_cells", 1))
        max_seed_attempts = int(dcfg.get("max_seed_attempts", 500))
        mask = self._load_current_validity_mask() if require_valid_current else None
        if require_valid_current and mask is None:
            raise RuntimeError(
                "domain.require_valid_current is enabled but the current forcing file could not be read; "
                "check opendrift.forcing.current_file and the xarray/netCDF4 installation."
            )
        start_time = (
            datetime.fromisoformat(self.ocfg["start_time"].replace("Z", "+00:00"))
            .astimezone(timezone.utc)
            .replace(tzinfo=None)
        )
        categories = list(obj_cfg.get("object_categories", [obj_cfg.get("default_category", "person-in-water")]))
        betas = obj_cfg.get("leeway_coefficients", {})
        cases: list[CaseConfig] = []
        for case_id in range(int(icfg["num_cases"])):
            lon = float(rng.uniform(float(dcfg["lon_min"]), float(dcfg["lon_max"])))
            lat = float(rng.uniform(float(dcfg["lat_min"]), float(dcfg["lat_max"])))
            if mask is not None:
                # Rejection-sample until the seed sits on a grid cell with valid current data (i.e. water).
                attempts = 1
                while not self._seed_location_is_valid(lon, lat, mask, margin_cells):
                    if attempts >= max_seed_attempts:
                        raise RuntimeError(
                            f"Could not find a seed location with valid current data for case {case_id} "
                            f"after {max_seed_attempts} attempts; shrink the domain or lower valid_current_margin_cells."
                        )
                    lon = float(rng.uniform(float(dcfg["lon_min"]), float(dcfg["lon_max"])))
                    lat = float(rng.uniform(float(dcfg["lat_min"]), float(dcfg["lat_max"])))
                    attempts += 1
            cases.append(
                CaseConfig(
                    case_id=case_id,
                    lon=lon,
                    lat=lat,
                    start_time=start_time + timedelta(minutes=float(rng.uniform(-icfg["initial_time_uncertainty_minutes"], icfg["initial_time_uncertainty_minutes"]))),
                    ensemble_size=int(icfg["ensemble_size"]),
                    object_category=str(categories[case_id % len(categories)]),
                    initial_position_uncertainty_m=float(icfg["initial_position_uncertainty_m"]),
                    initial_time_uncertainty_minutes=float(icfg["initial_time_uncertainty_minutes"]),
                    leeway_beta=float(rng.uniform(float(betas["beta_min"]), float(betas["beta_max"]))),
                )
            )
        return cases

    def seed_case(self, case_config: CaseConfig) -> dict[str, Any]:
        return {
            "lon": case_config.lon,
            "lat": case_config.lat,
            "time": case_config.start_time,
            "ensemble_size": case_config.ensemble_size,
            "object_category": case_config.object_category,
            "radius_m": case_config.initial_position_uncertainty_m,
            "leeway_beta": case_config.leeway_beta,
        }

    def _run_synthetic_fallback_case(
        self,
        case_config: CaseConfig,
        forcing_source: str,
        *,
        run_mode: str,
        failure_reason: str | None,
        time_coverage_ok: bool,
        reader_summary: dict[str, Any],
    ) -> Path:
        dt_seconds = int(self.ocfg["dt_seconds"])
        past_len = int(self.cfg["data"]["past_len"])
        future_len = int(self.cfg["data"]["future_len"])
        total_steps = past_len + future_len
        seed = int(self.cfg.get("seed", 42)) + int(case_config.case_id)
        rng = np.random.default_rng(seed)
        forcing_meta: dict[str, Any] = {}
        forcing = synthetic_forcing_series(total_steps, dt_seconds, rng, case_index=case_config.case_id, metadata=forcing_meta)

        meters_per_deg_lat = 111_320.0
        meters_per_deg_lon = meters_per_deg_lat * np.cos(np.deg2rad(case_config.lat))
        start_lon = rng.normal(case_config.lon, case_config.initial_position_uncertainty_m / meters_per_deg_lon, size=case_config.ensemble_size)
        start_lat = rng.normal(case_config.lat, case_config.initial_position_uncertainty_m / meters_per_deg_lat, size=case_config.ensemble_size)
        lon = np.zeros((case_config.ensemble_size, total_steps), dtype=np.float32)
        lat = np.zeros((case_config.ensemble_size, total_steps), dtype=np.float32)
        lon[:, 0] = start_lon.astype(np.float32)
        lat[:, 0] = start_lat.astype(np.float32)

        for t in range(1, total_steps):
            current_u = forcing.current_u[t - 1]
            current_v = forcing.current_v[t - 1]
            wind_u = forcing.wind_u[t - 1]
            wind_v = forcing.wind_v[t - 1]
            wave_u = forcing.wave_u[t - 1]
            wave_v = forcing.wave_v[t - 1]
            vel_u = current_u + case_config.leeway_beta * wind_u + 0.35 * wave_u + rng.normal(scale=0.05, size=case_config.ensemble_size)
            vel_v = current_v + case_config.leeway_beta * wind_v + 0.35 * wave_v + rng.normal(scale=0.05, size=case_config.ensemble_size)
            dx_m = vel_u * dt_seconds
            dy_m = vel_v * dt_seconds
            lon[:, t] = lon[:, t - 1] + (dx_m / meters_per_deg_lon).astype(np.float32)
            lat[:, t] = lat[:, t - 1] + (dy_m / meters_per_deg_lat).astype(np.float32)

        payload = {
            "lon": lon,
            "lat": lat,
            "current_u": forcing.current_u,
            "current_v": forcing.current_v,
            "wind_u": forcing.wind_u,
            "wind_v": forcing.wind_v,
            "wave_u": forcing.wave_u,
            "wave_v": forcing.wave_v,
            "object_category": np.asarray(case_config.object_category),
            "leeway_beta": np.asarray(case_config.leeway_beta, dtype=np.float32),
            "initial_position_uncertainty_m": np.asarray(case_config.initial_position_uncertainty_m, dtype=np.float32),
            "initial_time_uncertainty_minutes": np.asarray(case_config.initial_time_uncertainty_minutes, dtype=np.float32),
            "dt_seconds": np.asarray(dt_seconds, dtype=np.float32),
            "forcing_source": np.asarray(forcing_source),
            "run_mode": np.asarray(run_mode),
            "failure_reason": np.asarray(failure_reason or ""),
            "time_coverage_ok": np.asarray(time_coverage_ok),
            "reader_summary_json": np.asarray(json.dumps(reader_summary)),
            "coastline": synthetic_coastline(self.ocfg["domain"]).astype(np.float32),
        }
        out_path = self.output_dir / f"case_{case_config.case_id:05d}.npz"
        np.savez_compressed(out_path, **payload)
        return out_path

    def run_case(self, case_id: int) -> Path | None:
        """Run one case; returns the raw output path, or None when the case failed in strict skip mode."""
        self.check_dependencies()
        case_config = self._case_configs()[case_id]
        model = self.build_model()
        model, forcing_source, reader_summary, time_coverage_ok = self.add_environmental_readers(model, case_config)
        run_mode = "real_opendrift" if model is not None else "local_fallback"
        failure_reason: str | None = None
        if model is None:
            out_path = self._run_synthetic_fallback_case(
                case_config,
                forcing_source,
                run_mode="local_fallback",
                failure_reason="OpenDrift model unavailable or readers not configured",
                time_coverage_ok=time_coverage_ok,
                reader_summary=reader_summary,
            )
        else:  # pragma: no cover - depends on local OpenDrift installation
            seed = self.seed_case(case_config)
            try:
                object_type = self._resolve_object_type(model, str(seed["object_category"]))
                model.seed_elements(
                    lon=seed["lon"],
                    lat=seed["lat"],
                    radius=seed["radius_m"],
                    number=seed["ensemble_size"],
                    time=seed["time"],
                    object_type=object_type,
                )
                required_hours = ((int(self.cfg["data"]["past_len"]) + int(self.cfg["data"]["future_len"]) - 1) * int(self.ocfg["output_interval_seconds"])) / 3600.0
                duration = timedelta(hours=max(float(self.ocfg["forecast_horizon_hours"]), required_hours))
                outfile = str(self.output_dir / f"case_{case_config.case_id:05d}.nc")
                model.run(
                    duration=duration,
                    time_step=int(self.ocfg["dt_seconds"]),
                    time_step_output=int(self.ocfg["output_interval_seconds"]),
                    outfile=outfile,
                )
                out_path = Path(outfile)
            except Exception as exc:
                if not bool(self.ocfg.get("forcing", {}).get("allow_synthetic_fallback", False)):
                    if bool(self.ocfg.get("forcing", {}).get("skip_failed_cases", False)):
                        # Strict mode: record the failure and produce no data for this case (never fabricate).
                        stale = Path(self.output_dir / f"case_{case_config.case_id:05d}.nc")
                        if stale.exists():
                            stale.unlink()
                        self._metadata["cases"].append(
                            {
                                "case_id": case_config.case_id,
                                "path": None,
                                "forcing_source": forcing_source,
                                "run_mode": "failed",
                                "failure_reason": str(exc),
                                "time_coverage_ok": time_coverage_ok,
                                "reader_summary": reader_summary,
                                "object_category": case_config.object_category,
                            }
                        )
                        return None
                    raise RuntimeError(f"OpenDrift run failed for case {case_id}: {exc}") from exc
                failure_reason = str(exc)
                run_mode = "local_fallback"
                forcing_source = "local_fallback"
                out_path = self._run_synthetic_fallback_case(
                    case_config,
                    forcing_source,
                    run_mode=run_mode,
                    failure_reason=failure_reason,
                    time_coverage_ok=time_coverage_ok,
                    reader_summary=reader_summary,
                )
        self._metadata["cases"].append(
            {
                "case_id": case_config.case_id,
                "path": str(out_path),
                "forcing_source": forcing_source,
                "run_mode": run_mode,
                "failure_reason": failure_reason,
                "time_coverage_ok": time_coverage_ok,
                "reader_summary": reader_summary,
                "object_category": case_config.object_category,
            }
        )
        self._metadata["forcing_source"] = forcing_source
        return out_path

    def run_all_cases(self) -> list[Path]:
        paths: list[Path] = []
        allow_case_fallback = bool(self.ocfg.get("forcing", {}).get("allow_synthetic_fallback", False))
        for case in self._case_configs():
            try:
                out_path = self.run_case(case.case_id)
                if out_path is not None:
                    paths.append(out_path)
            except Exception as exc:
                if not allow_case_fallback:
                    raise
                fallback_path = self._run_synthetic_fallback_case(
                    case,
                    "local_fallback",
                    run_mode="local_fallback",
                    failure_reason=str(exc),
                    time_coverage_ok=False,
                    reader_summary={},
                )
                self._metadata["cases"].append(
                    {
                        "case_id": case.case_id,
                        "path": str(fallback_path),
                        "forcing_source": "local_fallback",
                        "run_mode": "local_fallback",
                        "failure_reason": str(exc),
                        "time_coverage_ok": False,
                        "reader_summary": {},
                        "object_category": case.object_category,
                    }
                )
                self._metadata["forcing_source"] = "hybrid_case_fallback"
                paths.append(fallback_path)
        self.save_metadata()
        return paths

    def save_metadata(self) -> Path:
        path = self.output_dir / "metadata.json"
        path.write_text(json.dumps(self._metadata, indent=2), encoding="utf-8")
        return path
