"""Local NASA POWER collection CLI; writes only to the separate weather tree."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import json
import logging
from pathlib import Path
import tempfile
from typing import Any

import pandas as pd

from ml_engine.data_collection.atomic_publish import atomic_publish_dataframes

from .client import NASAPowerClient
from .errors import WeatherError, WeatherValidationError
from .schemas import WEATHER_COLUMNS, WeatherLocation
from .validation import build_weather_quality_report, normalize_power_payload

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCATION_CATALOG = Path(__file__).with_name("locations.json")
DEFAULT_WEATHER_ROOT = PROJECT_ROOT / "datasets" / "weather"
logger = logging.getLogger(__name__)


def load_locations(path: Path = DEFAULT_LOCATION_CATALOG) -> dict[str, WeatherLocation]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise WeatherValidationError("Could not load weather location catalog.") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("locations"), list):
        raise WeatherValidationError("Weather location catalog must contain a locations list.")
    locations: dict[str, WeatherLocation] = {}
    for item in payload["locations"]:
        location = WeatherLocation.from_dict(item)
        if location.location_id in locations:
            raise WeatherValidationError("Weather location IDs must be unique.")
        locations[location.location_id] = location
    return locations


def _atomic_write_json(destination: Path, payload: dict[str, Any]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".tmp", prefix=f".{destination.name}.",
        dir=destination.parent, delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _merge_history(existing: pd.DataFrame, incoming: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    keys = ["location_id", "observation_date"]
    if incoming.duplicated(keys).any():
        raise WeatherValidationError("Incoming weather has duplicate location/date keys.")
    if existing.empty:
        return incoming.copy(), 0
    missing = sorted(set(WEATHER_COLUMNS) - set(existing.columns))
    if missing:
        raise WeatherValidationError("Existing weather data has an incompatible schema.")
    old = existing.copy()
    old["observation_date"] = pd.to_datetime(old["observation_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    if old[keys].isna().any().any():
        raise WeatherValidationError("Existing weather data contains missing keys; refusing to replace it.")
    duplicate_count = int(old.duplicated(keys).sum())
    old = old.drop_duplicates(keys, keep="last")
    incoming_keys = set(map(tuple, incoming[keys].itertuples(index=False, name=None)))
    retained = old.loc[
        [tuple(row) not in incoming_keys for row in old[keys].itertuples(index=False, name=None)]
    ]
    merged = pd.concat([retained, incoming], ignore_index=True)
    merged = merged.sort_values(keys, kind="stable").reset_index(drop=True)
    if merged.duplicated(keys).any():
        raise WeatherValidationError("Merged weather still contains duplicate location/date keys.")
    return merged[WEATHER_COLUMNS], duplicate_count


def collect_weather(
    location: WeatherLocation,
    start_date: date,
    end_date: date,
    *,
    client: NASAPowerClient | None = None,
    weather_root: Path = DEFAULT_WEATHER_ROOT,
    as_of: date | None = None,
) -> dict[str, Any]:
    """Fetch, validate, snapshot and atomically publish one weather location."""
    if start_date > end_date:
        raise WeatherValidationError("start_date must be on or before end_date.")
    service = client or NASAPowerClient()
    payload = service.fetch_daily(location, start_date, end_date)
    collected_at = datetime.now(timezone.utc)
    incoming = normalize_power_payload(payload, location, collected_at)
    if incoming.empty:
        raise WeatherValidationError("NASA POWER returned no dates; previous weather outputs were preserved.")

    root = Path(weather_root)
    processed = root / "processed"
    raw_path = root / "raw" / f"nasa_power_{location.location_id}_{collected_at:%Y%m%dT%H%M%SZ}.json"
    dataset_path = processed / "weather_observations.csv"
    report_path = processed / "weather_collection_quality.csv"
    existing = pd.DataFrame(columns=WEATHER_COLUMNS)
    if dataset_path.exists():
        try:
            existing = pd.read_csv(dataset_path, encoding="utf-8-sig")
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise WeatherValidationError("Existing weather observations could not be read; previous data was preserved.") from exc
    merged, old_duplicates = _merge_history(existing, incoming)
    report, summary = build_weather_quality_report(incoming, start_date, end_date, location, as_of=as_of)
    summary["previous_duplicate_rows_removed"] = old_duplicates
    summary["new_records"] = len(incoming)
    report["previous_duplicate_rows_removed"] = old_duplicates
    report["new_records"] = len(incoming)
    # Keep the raw service response for provenance and later reprocessing.
    _atomic_write_json(raw_path, payload)
    try:
        atomic_publish_dataframes({dataset_path: merged, report_path: report})
    except (OSError, ValueError) as exc:
        raise WeatherError("Weather outputs could not be safely published; previous processed data was preserved.") from exc
    logger.info(
        "weather_collection_summary location_id=%s records=%d invalid=%d missing_dates=%d freshness=%s",
        location.location_id, len(incoming), summary["invalid_observations"],
        summary["missing_date_count"], summary["freshness_status"],
    )
    return {**summary, "raw_snapshot": raw_path.name, "dataset": dataset_path.name, "quality_report": report_path.name}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--location-id", default="kolkata_city_reference")
    parser.add_argument("--location-catalog", type=Path, default=DEFAULT_LOCATION_CATALOG)
    parser.add_argument("--start-date", required=True, help="First date, YYYY-MM-DD")
    parser.add_argument("--end-date", required=True, help="Last date, YYYY-MM-DD")
    parser.add_argument("--weather-root", type=Path, default=DEFAULT_WEATHER_ROOT)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true", help="Fetch and validate without publishing files")
    args = parser.parse_args(argv)
    try:
        start_date = date.fromisoformat(args.start_date)
        end_date = date.fromisoformat(args.end_date)
        locations = load_locations(args.location_catalog)
        if args.location_id not in locations:
            raise WeatherValidationError(f"Unknown weather location ID {args.location_id!r}.")
        location = locations[args.location_id]
        if args.dry_run:
            payload = NASAPowerClient(timeout_seconds=args.timeout, max_retries=args.retries).fetch_daily(
                location, start_date, end_date,
            )
            rows = normalize_power_payload(payload, location)
            report, summary = build_weather_quality_report(rows, start_date, end_date, location)
            summary["new_records"] = len(rows)
            summary.pop("raw_snapshot", None)
            print(json.dumps(summary, sort_keys=True))
            return 0
        result = collect_weather(
            location, start_date, end_date,
            client=NASAPowerClient(timeout_seconds=args.timeout, max_retries=args.retries),
            weather_root=args.weather_root,
        )
        print(json.dumps(result, sort_keys=True))
    except (ValueError, WeatherError) as exc:
        logger.error("Weather collection failed: %s", exc)
        print(json.dumps({"status": "failed", "error": str(exc)}, sort_keys=True))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
