"""Normalize and validate NASA POWER daily weather payloads."""

from __future__ import annotations

from datetime import date, datetime, timezone
import math
from typing import Any

import pandas as pd

from .errors import WeatherValidationError
from .schemas import WEATHER_COLUMNS, WeatherLocation

POWER_TO_CROPWISE = {
    "PRECTOTCORR": ("rainfall_mm", "mm/day"),
    "T2M": ("temperature_mean_c", "C"),
    "T2M_MIN": ("temperature_min_c", "C"),
    "T2M_MAX": ("temperature_max_c", "C"),
    "RH2M": ("relative_humidity_percent", "%"),
    "WS10M": ("wind_speed_10m_m_s", "m/s"),
}
VALIDATION_RANGES = {
    "rainfall_mm": (0.0, 1000.0),
    "temperature_mean_c": (-90.0, 65.0),
    "temperature_min_c": (-90.0, 65.0),
    "temperature_max_c": (-90.0, 65.0),
    "relative_humidity_percent": (0.0, 100.0),
    "wind_speed_10m_m_s": (0.0, 100.0),
}


def _float_or_missing(value: Any, fill_value: float) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number == fill_value:
        return None
    return number


def normalize_power_payload(
    payload: dict[str, Any], location: WeatherLocation, collection_timestamp: datetime | None = None,
) -> pd.DataFrame:
    """Convert POWER's date-keyed parameter maps to one row per reported date."""
    try:
        properties = payload["properties"]
        parameter_values = properties["parameter"]
        units = payload["parameters"]
        header = payload["header"]
        grid_lon, grid_lat, *_ = payload["geometry"]["coordinates"]
    except (KeyError, TypeError, ValueError) as exc:
        raise WeatherValidationError("NASA POWER payload is missing required metadata or parameter values.") from exc
    for parameter, (_, expected_unit) in POWER_TO_CROPWISE.items():
        if parameter not in parameter_values or not isinstance(parameter_values[parameter], dict):
            raise WeatherValidationError(f"NASA POWER payload is missing daily parameter {parameter}.")
        if units.get(parameter, {}).get("units") != expected_unit:
            raise WeatherValidationError(f"NASA POWER unit mismatch for {parameter}.")
    try:
        requested_start = datetime.strptime(str(header["start"]), "%Y%m%d").date()
        requested_end = datetime.strptime(str(header["end"]), "%Y%m%d").date()
        fill_value = float(header["fill_value"])
    except (KeyError, TypeError, ValueError) as exc:
        raise WeatherValidationError("NASA POWER payload has invalid date or fill-value metadata.") from exc
    if requested_start > requested_end:
        raise WeatherValidationError("NASA POWER payload date range is reversed.")
    timestamp = collection_timestamp or datetime.now(timezone.utc)
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    timestamp_text = timestamp.astimezone(timezone.utc).isoformat()
    all_dates: set[date] = set()
    parsed: dict[str, dict[date, float | None]] = {}
    for parameter, daily_map in parameter_values.items():
        if parameter not in POWER_TO_CROPWISE:
            continue
        parsed[parameter] = {}
        for raw_day, raw_value in daily_map.items():
            try:
                day = datetime.strptime(str(raw_day), "%Y%m%d").date()
            except ValueError:
                continue
            if requested_start <= day <= requested_end:
                all_dates.add(day)
                parsed[parameter][day] = _float_or_missing(raw_value, fill_value)

    rows: list[dict[str, Any]] = []
    for day in sorted(all_dates):
        values: dict[str, float | None] = {}
        missing: list[str] = []
        for parameter, (column, _) in POWER_TO_CROPWISE.items():
            value = parsed.get(parameter, {}).get(day)
            values[column] = value
            if value is None:
                missing.append(column)
        flags: list[str] = []
        for column, value in values.items():
            lower, upper = VALIDATION_RANGES[column]
            if value is not None and not lower <= value <= upper:
                flags.append(f"{column}_outside_valid_range")
        low, mean, high = (
            values["temperature_min_c"], values["temperature_mean_c"], values["temperature_max_c"]
        )
        if low is not None and mean is not None and mean < low:
            flags.append("temperature_mean_below_minimum")
        if mean is not None and high is not None and mean > high:
            flags.append("temperature_mean_above_maximum")
        if low is not None and high is not None and low > high:
            flags.append("temperature_minimum_above_maximum")
        rows.append({
            "location_id": location.location_id,
            "location_name": location.name,
            "state": location.state,
            "district": location.district,
            "observation_date": day.isoformat(),
            "latitude": float(grid_lat),
            "longitude": float(grid_lon),
            "requested_latitude": location.latitude,
            "requested_longitude": location.longitude,
            **values,
            "weather_source": "NASA POWER",
            "source_dataset": "POWER daily meteorological analysis/reanalysis",
            "source_api_version": str(header.get("api", {}).get("version", "unknown")),
            "source_collection_timestamp_utc": timestamp_text,
            "available_at_utc": timestamp_text,
            "quality_status": "invalid" if flags else "partial" if missing else "valid",
            "missing_variables": ";".join(missing),
            "quality_flags": ";".join(flags),
        })
    return pd.DataFrame(rows, columns=WEATHER_COLUMNS)


def build_weather_quality_report(
    observations: pd.DataFrame,
    start_date: date,
    end_date: date,
    location: WeatherLocation,
    *,
    as_of: date | None = None,
    stale_after_days: int = 7,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate keys, dates, units-derived values, freshness and gaps."""
    if start_date > end_date:
        raise WeatherValidationError("start_date must be on or before end_date.")
    if stale_after_days < 0:
        raise WeatherValidationError("stale_after_days must be non-negative.")
    required = {"location_id", "observation_date", "weather_source", *VALIDATION_RANGES}
    missing_columns = sorted(required - set(observations.columns))
    if missing_columns:
        raise WeatherValidationError(f"Weather dataset is missing columns: {', '.join(missing_columns)}.")
    data = observations.copy()
    dates = pd.to_datetime(data["observation_date"], errors="coerce").dt.date
    invalid_dates = int(dates.isna().sum())
    data["_date"] = dates
    duplicate_count = int(data.duplicated(["location_id", "_date"]).sum())
    expected_dates = set(pd.date_range(start_date, end_date, freq="D").date)
    observed_dates = set(dates.dropna())
    missing_dates = sorted(expected_dates - observed_dates)
    unexpected_dates = sorted(observed_dates - expected_dates)
    invalid_rows = int(data.get("quality_status", pd.Series("valid", index=data.index)).eq("invalid").sum())
    partial_rows = int(data.get("quality_status", pd.Series("valid", index=data.index)).eq("partial").sum())
    as_of_date = as_of or date.today()
    latest = max(observed_dates) if observed_dates else None
    age_days = (as_of_date - latest).days if latest else None
    freshness = "missing" if latest is None else "future_dated" if age_days < 0 else (
        "stale" if age_days > stale_after_days else "fresh"
    )
    summary = {
        "report_date": as_of_date.isoformat(),
        "location_id": location.location_id,
        "district": location.district,
        "state": location.state,
        "requested_start_date": start_date.isoformat(),
        "requested_end_date": end_date.isoformat(),
        "total_observations": len(data),
        "valid_observations": int(data.get("quality_status", pd.Series("valid", index=data.index)).eq("valid").sum()),
        "partial_observations": partial_rows,
        "invalid_observations": invalid_rows,
        "invalid_date_rows": invalid_dates,
        "duplicate_location_date_rows": duplicate_count,
        "missing_date_count": len(missing_dates),
        "missing_dates": ";".join(day.isoformat() for day in missing_dates),
        "unexpected_date_count": len(unexpected_dates),
        "latest_observation_date": latest.isoformat() if latest else "",
        "days_since_latest": age_days if age_days is not None else "",
        "freshness_status": freshness,
        "weather_source": "NASA POWER",
        "source_dataset": "POWER daily meteorological analysis/reanalysis",
    }
    report = pd.DataFrame([summary])
    report.attrs["unexpected_dates"] = unexpected_dates
    return report, summary
