"""NASA POWER daily point API client with bounded retry and payload checks."""

from __future__ import annotations

import logging
import time
from datetime import date
from typing import Any

import requests

from .errors import WeatherAPIError
from .schemas import WeatherLocation

logger = logging.getLogger(__name__)
NASA_POWER_DAILY_ENDPOINT = "https://power.larc.nasa.gov/api/temporal/daily/point"
NASA_POWER_PARAMETERS = ("PRECTOTCORR", "T2M", "T2M_MIN", "T2M_MAX", "RH2M", "WS10M")


class NASAPowerClient:
    """Retrieve historical daily POWER meteorological analysis data."""

    def __init__(
        self,
        endpoint: str = NASA_POWER_DAILY_ENDPOINT,
        timeout_seconds: float = 30,
        max_retries: int = 2,
        session: requests.Session | None = None,
    ) -> None:
        if timeout_seconds <= 0 or max_retries < 0:
            raise ValueError("timeout_seconds must be positive and max_retries non-negative.")
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.session = session or requests.Session()

    @staticmethod
    def build_params(location: WeatherLocation, start_date: date, end_date: date) -> dict[str, str]:
        if start_date > end_date:
            raise ValueError("start_date must be on or before end_date.")
        return {
            "parameters": ",".join(NASA_POWER_PARAMETERS),
            "community": "AG",
            "longitude": f"{location.longitude:.4f}",
            "latitude": f"{location.latitude:.4f}",
            "start": start_date.strftime("%Y%m%d"),
            "end": end_date.strftime("%Y%m%d"),
            "format": "JSON",
            "time-standard": "UTC",
        }

    def fetch_daily(self, location: WeatherLocation, start_date: date, end_date: date) -> dict[str, Any]:
        params = self.build_params(location, start_date, end_date)
        last_message = "request failed"
        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.get(self.endpoint, params=params, timeout=self.timeout_seconds)
            except (requests.Timeout, requests.ConnectionError):
                last_message = "connection failed"
                if attempt < self.max_retries:
                    time.sleep(min(2 ** attempt, 4))
                    continue
                raise WeatherAPIError("NASA POWER request failed after retries (connection failure).") from None
            if response.status_code == 429 or response.status_code >= 500:
                last_message = f"HTTP {response.status_code}"
                if attempt < self.max_retries:
                    time.sleep(min(2 ** attempt, 4))
                    continue
            elif not response.ok:
                raise WeatherAPIError(f"NASA POWER returned HTTP {response.status_code}.")
            else:
                try:
                    payload = response.json()
                except (ValueError, requests.JSONDecodeError):
                    raise WeatherAPIError("NASA POWER response was not valid JSON.") from None
                if not isinstance(payload, dict):
                    raise WeatherAPIError("NASA POWER response must be a JSON object.")
                if payload.get("type") == "Feature" and isinstance(
                    payload.get("properties", {}).get("parameter"), dict,
                ):
                    logger.info("Retrieved NASA POWER daily data for location %s", location.location_id)
                    return payload
                raise WeatherAPIError("NASA POWER response lacks the expected daily parameter object.")
        raise WeatherAPIError(f"NASA POWER request failed after retries ({last_message}).")
