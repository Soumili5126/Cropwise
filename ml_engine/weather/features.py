"""Weather features that use only data available before forecast issue time."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from .errors import WeatherValidationError


def build_past_weather_features(
    observations: pd.DataFrame,
    location_id: str,
    issue_timestamp_utc: datetime,
) -> dict[str, object]:
    """Summarize 7/30-day weather strictly before issue time and ingest time.

    Historical backfills acquired after an old forecast issue time are excluded
    even when their observation dates precede that issue. This prevents a
    retrospective download from masquerading as information then available.
    """
    if issue_timestamp_utc.tzinfo is None:
        raise WeatherValidationError("issue_timestamp_utc must include a timezone.")
    issue_time = issue_timestamp_utc.astimezone(timezone.utc)
    required = {"location_id", "observation_date", "available_at_utc", "quality_status"}
    missing = sorted(required - set(observations.columns))
    if missing:
        raise WeatherValidationError(f"Weather feature input is missing columns: {', '.join(missing)}.")
    data = observations.loc[
        observations["location_id"].astype("string").eq(location_id)
        & observations["quality_status"].astype("string").isin(("valid", "partial"))
    ].copy()
    data["observation_date"] = pd.to_datetime(data["observation_date"], errors="coerce").dt.date
    data["available_at_utc"] = pd.to_datetime(data["available_at_utc"], errors="coerce", utc=True)
    issue_day = issue_time.date()
    data = data.loc[
        data["observation_date"].notna()
        & data["observation_date"].lt(issue_day)
        & data["available_at_utc"].le(pd.Timestamp(issue_time))
    ]
    for column in (
        "rainfall_mm", "temperature_mean_c", "temperature_min_c", "temperature_max_c",
        "relative_humidity_percent", "wind_speed_10m_m_s",
    ):
        if column in data:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    last_7_start = issue_day - timedelta(days=7)
    last_30_start = issue_day - timedelta(days=30)
    recent_7 = data.loc[data["observation_date"].ge(last_7_start)]
    recent_30 = data.loc[data["observation_date"].ge(last_30_start)]

    def rainfall_sum(rows: pd.DataFrame) -> float | None:
        if "rainfall_mm" not in rows:
            return None
        value = rows["rainfall_mm"].sum(min_count=1)
        return float(value) if pd.notna(value) else None

    def mean(rows: pd.DataFrame, column: str) -> float | None:
        if column not in rows:
            return None
        value = rows[column].mean()
        return float(value) if pd.notna(value) else None

    return {
        "location_id": location_id,
        "issue_timestamp_utc": issue_time.isoformat(),
        "rainfall_sum_previous_7_days_mm": rainfall_sum(recent_7),
        "rainfall_sum_previous_30_days_mm": rainfall_sum(recent_30),
        "temperature_mean_previous_7_days_c": mean(recent_7, "temperature_mean_c"),
        "temperature_min_previous_7_days_c": mean(recent_7, "temperature_min_c"),
        "temperature_max_previous_7_days_c": mean(recent_7, "temperature_max_c"),
        "relative_humidity_mean_previous_7_days_percent": mean(recent_7, "relative_humidity_percent"),
        "wind_speed_mean_previous_7_days_m_s": mean(recent_7, "wind_speed_10m_m_s"),
        "weather_days_previous_7_days": int(recent_7["observation_date"].nunique()),
        "weather_days_previous_30_days": int(recent_30["observation_date"].nunique()),
    }
