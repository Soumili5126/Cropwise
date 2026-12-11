"""Collect bounded district/crop samples from the existing OGD mandi API."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Any

from ml_engine.data_collection.api_client import DataGovAPIClient
from ml_engine.data_collection.config import APIConfig
from ml_engine.agriculture.geography_audit import GEOGRAPHY_PATH, RESEARCH_DIR

logger = logging.getLogger(__name__)
DEFAULT_OUTPUT = RESEARCH_DIR / "source_snapshots" / "mandi"
LATEST_SAMPLE_LIMIT = 100


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=f".{path.name}.", suffix=".tmp",
        dir=path.parent, delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def collect_candidate_market_snapshots(
    *,
    config: APIConfig | None = None,
    output_dir: Path = DEFAULT_OUTPUT,
    geography_path: Path = GEOGRAPHY_PATH,
    max_workers: int = 3,
) -> list[dict[str, Any]]:
    """Fetch first-record count metadata and last 100 source records per candidate."""
    if max_workers < 1 or max_workers > 4:
        raise ValueError("max_workers must be between 1 and 4.")
    try:
        geography = json.loads(Path(geography_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Could not read district-crop geography candidates.") from exc
    candidates = sorted({
        (str(district["name"]), str(crop).title())
        for district in geography.get("districts", [])
        for crop in district.get("candidate_crops", [])
    })
    settings = config or APIConfig.from_env()

    def fetch_one(district: str, commodity: str) -> dict[str, Any]:
        client = DataGovAPIClient(settings)
        filters = {"state": "West Bengal", "district": district, "commodity": commodity}
        first_page = client.fetch_page(0, 1, filters)
        total = int(first_page.get("total", len(first_page["records"])))
        offset = max(0, total - LATEST_SAMPLE_LIMIT)
        latest_page = client.fetch_page(offset, LATEST_SAMPLE_LIMIT, filters)
        rows = latest_page["records"]
        timestamp = datetime.now(timezone.utc).isoformat()
        safe_district = district.casefold().replace(" ", "_")
        path = Path(output_dir) / f"{commodity.casefold()}_{safe_district}.json"
        payload = {
            "source": "Data.gov.in / AGMARKNET",
            "dataset_resource_id": settings.resource_id,
            "query_as_of_utc": timestamp,
            "filters": filters,
            "source_total_rows_for_filter": total,
            "latest_sample_offset": offset,
            "latest_sample_limit": LATEST_SAMPLE_LIMIT,
            "latest_sample_returned": len(rows),
            "first_source_record": first_page["records"][0] if first_page["records"] else None,
            "latest_sample_records": rows,
        }
        _atomic_json(path, payload)
        dates = []
        for row in rows:
            raw_date = str(row.get("Arrival_Date", "")).strip()
            if raw_date:
                try:
                    dates.append(datetime.strptime(raw_date, "%d/%m/%Y").date())
                except ValueError:
                    continue
        markets = sorted({str(row.get("Market", "")).strip() for row in rows if row.get("Market")})
        varieties = sorted({str(row.get("Variety", "")).strip() for row in rows if row.get("Variety")})
        return {
            "snapshot_date_utc": timestamp,
            "state": "West Bengal",
            "district": district,
            "crop": commodity.casefold(),
            "source_total_rows_for_filter": total,
            "earliest_available_date_sample": str(first_page["records"][0].get("Arrival_Date", "")) if first_page["records"] else "",
            "latest_available_date_in_sample": max(dates).isoformat() if dates else "",
            "latest_sample_offset": offset,
            "latest_sample_rows": len(rows),
            "exact_market_labels_in_latest_sample": ";".join(markets),
            "varieties_in_latest_sample": ";".join(varieties),
            "snapshot_file": path.name,
            "query_status": "records_found" if rows else "no_records",
        }

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(fetch_one, district, crop): (district, crop)
            for district, crop in candidates
        }
        for future in as_completed(futures):
            district, crop = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                # Never emit request URLs: they may contain the API credential.
                logger.error("Could not snapshot %s %s market coverage (%s).", district, crop, type(exc).__name__)
                results.append({
                    "snapshot_date_utc": datetime.now(timezone.utc).isoformat(),
                    "state": "West Bengal",
                    "district": district,
                    "crop": crop.casefold(),
                    "source_total_rows_for_filter": None,
                    "earliest_available_date_sample": "",
                    "latest_available_date_in_sample": "",
                    "latest_sample_offset": None,
                    "latest_sample_rows": 0,
                    "exact_market_labels_in_latest_sample": "",
                    "varieties_in_latest_sample": "",
                    "snapshot_file": "",
                    "query_status": "query_failed",
                })
    results.sort(key=lambda row: (row["district"], row["crop"]))
    index_path = Path(output_dir) / "candidate_market_query_index.json"
    _atomic_json(index_path, {"snapshots": results})
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-workers", type=int, default=3)
    args = parser.parse_args()
    results = collect_candidate_market_snapshots(output_dir=args.output_dir, max_workers=args.max_workers)
    print(json.dumps({
        "query_groups": len(results),
        "records_found": sum(item["query_status"] == "records_found" for item in results),
        "query_failures": sum(item["query_status"] == "query_failed" for item in results),
        "index_file": "candidate_market_query_index.json",
    }, sort_keys=True))
    return 0 if all(row["query_status"] != "query_failed" for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
