"""Location and daily weather record schemas."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any


@dataclass(frozen=True)
class WeatherLocation:
    location_id: str
    name: str
    state: str
    district: str
    location_type: str
    latitude: float
    longitude: float
    related_production_region_ids: tuple[str, ...] = ()
    related_market_ids: tuple[str, ...] = ()
    mapping_note: str = ""

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "WeatherLocation":
        if not isinstance(value, dict):
            raise ValueError("Each weather location must be an object.")
        location = cls(
            location_id=str(value.get("location_id", "")).strip(),
            name=str(value.get("name", "")).strip(),
            state=str(value.get("state", "")).strip(),
            district=str(value.get("district", "")).strip(),
            location_type=str(value.get("location_type", "")).strip(),
            latitude=float(value.get("latitude")), longitude=float(value.get("longitude")),
            related_production_region_ids=tuple(value.get("related_production_region_ids", ())),
            related_market_ids=tuple(value.get("related_market_ids", ())),
            mapping_note=str(value.get("mapping_note", "")),
        )
        if not all((location.location_id, location.name, location.state, location.district)):
            raise ValueError("Location ID, name, state and district are required.")
        if location.location_type not in {
            "weather_observation_location", "production_region", "wholesale_market",
        }:
            raise ValueError("location_type must be a weather location, production region, or wholesale market.")
        if not -90 <= location.latitude <= 90 or not -180 <= location.longitude <= 180:
            raise ValueError("Location coordinates are outside WGS84 bounds.")
        return location


@dataclass(frozen=True)
class WeatherRequest:
    location: WeatherLocation
    start_date: date
    end_date: date

    def __post_init__(self) -> None:
        if self.start_date > self.end_date:
            raise ValueError("start_date must be on or before end_date.")


WEATHER_COLUMNS = (
    "location_id", "location_name", "state", "district", "observation_date",
    "latitude", "longitude", "requested_latitude", "requested_longitude",
    "rainfall_mm", "temperature_mean_c", "temperature_min_c", "temperature_max_c",
    "relative_humidity_percent", "wind_speed_10m_m_s", "weather_source",
    "source_dataset", "source_api_version", "source_collection_timestamp_utc",
    "available_at_utc", "quality_status", "missing_variables", "quality_flags",
)

