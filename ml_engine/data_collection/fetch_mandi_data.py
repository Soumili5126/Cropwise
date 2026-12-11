"""Command-line collection and raw export for mandi price records."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Iterable

from .api_client import DataGovAPIClient
from .config import APIConfig
from .exceptions import DataGovAPIError

logger = logging.getLogger(__name__)
SUPPORTED_COMMODITIES = ("Tomato", "Potato", "Onion")
DEFAULT_STATE = "West Bengal"
RAW_DIR = Path(__file__).resolve().parents[2] / "datasets" / "raw"


def deduplicate_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove exact duplicate source records while preserving first-seen order."""
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in records:
        key = json.dumps(record, sort_keys=True, separators=(",", ":"), default=str)
        if key not in seen:
            seen.add(key)
            unique.append(record)
    return unique


def write_exports(
    pages: list[dict[str, Any]], records: list[dict[str, Any]], output_dir: Path,
    commodity: str, collected_at: datetime | None = None,
) -> tuple[Path, Path]:
    """Write unmodified API page payloads and a flattened records CSV."""
    timestamp = (collected_at or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%S%fZ")
    stem = f"mandi_prices_{commodity.lower()}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{stem}.json"
    csv_path = output_dir / f"{stem}.csv"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump({"pages": pages}, file, ensure_ascii=False, indent=2)
    # Empty results still produce a valid empty CSV file.
    fieldnames = list(dict.fromkeys(key for row in records for key in row))
    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        if fieldnames:
            writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="raise")
            writer.writeheader()
            writer.writerows(records)
    return json_path, csv_path


def collect(
    client: DataGovAPIClient,
    commodity: str,
    state: str = DEFAULT_STATE,
    district: str | None = None,
    arrival_date: str | None = None,
    page_size: int | None = None,
    max_pages: int = 10000,
    output_dir: Path = RAW_DIR,
) -> tuple[Path, Path, int]:
    """Fetch every page, preserve raw payloads, and export deduplicated records."""
    if commodity not in SUPPORTED_COMMODITIES:
        raise ValueError(f"commodity must be one of: {', '.join(SUPPORTED_COMMODITIES)}")
    filters = {"state": state, "commodity": commodity}
    if district:
        filters["district"] = district
    if arrival_date:
        filters["arrival_date"] = arrival_date
    pages = list(client.iter_pages(filters=filters, page_size=page_size, max_pages=max_pages))
    records = deduplicate_records(record for page in pages for record in page["records"])
    json_path, csv_path = write_exports(pages, records, output_dir, commodity)
    logger.info("Collected %d unique records across %d pages", len(records), len(pages))
    if not records:
        logger.info("The API returned no records for the requested filters.")
    return json_path, csv_path, len(records)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default=DEFAULT_STATE)
    parser.add_argument("--commodity", required=True, choices=SUPPORTED_COMMODITIES)
    parser.add_argument("--district")
    parser.add_argument("--arrival-date", help="Exact date filter (format accepted by the API).")
    parser.add_argument("--start-date", help="Date ranges are not verified/supported by this client.")
    parser.add_argument("--end-date", help="Date ranges are not verified/supported by this client.")
    parser.add_argument("--page-size", type=int)
    parser.add_argument("--max-pages", type=int, default=10000)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.start_date or args.end_date:
        parser.error("date-range filtering is not verified; use --arrival-date for one exact date")
    try:
        config = APIConfig.from_env()
        client = DataGovAPIClient(config)
        json_path, csv_path, count = collect(
            client, args.commodity, args.state, args.district, args.arrival_date,
            args.page_size, args.max_pages,
        )
    except (DataGovAPIError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    print(f"Saved {count} unique records.\nRaw JSON: {json_path}\nCSV: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
