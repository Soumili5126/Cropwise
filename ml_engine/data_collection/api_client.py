"""Small, reusable client for the data.gov.in resource API."""
from __future__ import annotations

import logging
import time
from typing import Any, Iterator

import requests

from .config import APIConfig
from .exceptions import AuthenticationError, DataGovAPIError, InvalidResponseError

logger = logging.getLogger(__name__)
TRANSIENT_STATUS_CODES = {429, *range(500, 600)}
REQUEST_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.data.gov.in/",
    "User-Agent": "Mozilla/5.0",
}


class DataGovAPIClient:
    """Fetch record pages and preserve their decoded response payloads."""

    def __init__(self, config: APIConfig, session: requests.Session | None = None):
        self.config = config
        self.session = session or requests.Session()

    def build_params(
        self, offset: int, limit: int, filters: dict[str, str] | None = None
    ) -> dict[str, str | int]:
        """Build API parameters without logging or exposing the API key."""
        if offset < 0 or limit <= 0:
            raise ValueError("offset must be non-negative and limit must be positive")
        params: dict[str, str | int] = {
            "api-key": self.config.api_key,
            "format": "json",
            "offset": offset,
            "limit": limit,
        }
        names = self.config.filter_names or {
            "state": "State", "district": "District",
            "commodity": "Commodity", "arrival_date": "Arrival_Date",
        }
        for name, value in (filters or {}).items():
            if value:
                if name not in names:
                    raise ValueError(f"Unsupported filter: {name}")
                params[f"filters[{names[name]}]"] = value
        return params

    @staticmethod
    def _validate_payload(payload: Any) -> dict[str, Any]:
        """Require the documented records array, allowing a genuinely empty page."""
        if not isinstance(payload, dict):
            raise InvalidResponseError("API response must be a JSON object.")
        if "error" in payload:
            raise DataGovAPIError("The API returned an error response.")
        if "status" in payload and payload["status"] != "ok":
            raise DataGovAPIError("The API reported an unsuccessful response status.")
        if "records" not in payload or not isinstance(payload["records"], list):
            raise InvalidResponseError("API response must contain a records array.")
        if not all(isinstance(record, dict) for record in payload["records"]):
            raise InvalidResponseError("Each item in records must be a JSON object.")
        for field in ("total", "count", "limit", "offset"):
            if field not in payload:
                continue
            value = payload[field]
            if isinstance(value, bool):
                raise InvalidResponseError(
                    f"API response field '{field}' must be a non-negative integer."
                )
            if isinstance(value, str):
                try:
                    value = int(value)
                except ValueError as exc:
                    raise InvalidResponseError(
                        f"API response field '{field}' must be a non-negative integer."
                    ) from exc
            if not isinstance(value, int) or value < 0:
                raise InvalidResponseError(
                    f"API response field '{field}' must be a non-negative integer."
                )
            payload[field] = value
        return payload

    def fetch_page(
        self, offset: int, limit: int, filters: dict[str, str] | None = None
    ) -> dict[str, Any]:
        """Fetch one page with bounded retries for temporary failures."""
        params = self.build_params(offset, limit, filters)
        for attempt in range(self.config.max_retries + 1):
            try:
                response = self.session.get(
                    self.config.resolved_endpoint,
                    params=params,
                    headers=REQUEST_HEADERS,
                    timeout=self.config.timeout_seconds,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                if attempt >= self.config.max_retries:
                    # requests exceptions can include the full query URL, including api-key.
                    raise DataGovAPIError("API request failed after retries.") from None
                time.sleep(min(2 ** attempt, 8))
                continue

            if response.status_code in (401, 403):
                raise AuthenticationError("API authentication failed; check the configured key.")
            if response.status_code in TRANSIENT_STATUS_CODES:
                if attempt >= self.config.max_retries:
                    raise DataGovAPIError(
                        f"API returned HTTP {response.status_code} after retries."
                    )
                retry_after = response.headers.get("Retry-After")
                try:
                    delay = min(float(retry_after), 30) if retry_after else min(2 ** attempt, 8)
                except ValueError:
                    delay = min(2 ** attempt, 8)
                time.sleep(delay)
                continue
            if not response.ok:
                raise DataGovAPIError(f"API returned HTTP {response.status_code}.")
            try:
                payload = response.json()
            except (ValueError, requests.JSONDecodeError) as exc:
                raise InvalidResponseError("API response was not valid JSON.") from exc
            result = self._validate_payload(payload)
            logger.info("Fetched %d records at offset %d", len(result["records"]), offset)
            return result
        raise DataGovAPIError("API request failed unexpectedly.")

    def iter_pages(
        self,
        filters: dict[str, str] | None = None,
        page_size: int | None = None,
        max_pages: int = 10000,
    ) -> Iterator[dict[str, Any]]:
        """Yield pages until a short page is returned; max_pages bounds pagination."""
        size = page_size or self.config.page_size
        if size <= 0 or max_pages <= 0:
            raise ValueError("page_size and max_pages must be positive")
        offset = 0
        for _ in range(max_pages):
            payload = self.fetch_page(offset, size, filters)
            records = payload["records"]
            yield payload
            if len(records) < size:
                return
            offset += len(records)
        raise DataGovAPIError(f"Pagination stopped at safety limit ({max_pages} pages).")
