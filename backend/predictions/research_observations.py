"""Read-only district observation explorer over approved research artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from django.conf import settings

from .research_progress import ResearchArtifactError

PILOTS: dict[str, dict[str, str]] = {
    "Nadia": {
        "directory": "pilots/nadia_onion",
        "summary": "pilots/nadia_onion/pilot_summary.json",
        "manifest": "pilots/nadia_onion/collection_manifest.json",
        "history": "pilots/nadia_onion/historical_observations.csv",
        "conflicts": "pilots/nadia_onion/conflicting_observations.csv",
        "qualification": "pilots/nadia_onion/descriptive_readiness.csv",
    },
    "Hooghly": {
        "directory": "pilots/hooghly_onion",
        "summary": "pilots/hooghly_onion/pilot_summary.json",
        "manifest": "pilots/hooghly_onion/collection_manifest.json",
        "history": "pilots/hooghly_onion/historical_observations.csv",
        "conflicts": "pilots/hooghly_onion/conflicting_observations.csv",
        "qualification": "pilots/hooghly_onion/descriptive_readiness.csv",
    },
    "Purba Bardhaman": {
        "directory": "pilots/purba_bardhaman_onion",
        "summary": "pilots/purba_bardhaman_onion/pilot_summary.json",
        "manifest": "pilots/purba_bardhaman_onion/collection_manifest.json",
        "history": "pilots/purba_bardhaman_onion/historical_observations.csv",
        "conflicts": "pilots/purba_bardhaman_onion/conflicting_observations.csv",
        "qualification": "pilots/purba_bardhaman_onion/descriptive_readiness.csv",
    },
}
MAX_CSV_BYTES = 5_000_000
MAX_JSON_BYTES = 2_000_000
MAX_PAGE_FILES = 300
MAX_CHART_POINTS = 5_000
PRICE_UNIT = "INR/quintal"


def _approved_path(research_root: Path, relative_path: str) -> Path:
    root = research_root.resolve()
    path = (root / relative_path).resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ResearchArtifactError("Approved observation artifact is outside the research root.") from error
    return path


def _read_csv(research_root: Path, relative_path: str, required_fields: set[str]) -> list[dict[str, str]]:
    path = _approved_path(research_root, relative_path)
    if path.suffix != ".csv" or not path.is_file() or path.stat().st_size > MAX_CSV_BYTES:
        raise ResearchArtifactError("Approved observation CSV is unavailable or exceeds its size limit.")
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not required_fields.issubset(set(reader.fieldnames or [])):
                raise ResearchArtifactError("Approved observation CSV is missing required columns.")
            return list(reader)
    except csv.Error as error:
        raise ResearchArtifactError("Approved observation CSV is malformed.") from error


def _read_json(research_root: Path, relative_path: str) -> dict[str, Any]:
    path = _approved_path(research_root, relative_path)
    if path.suffix != ".json" or not path.is_file() or path.stat().st_size > MAX_JSON_BYTES:
        raise ResearchArtifactError("Approved observation metadata is unavailable or exceeds its size limit.")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ResearchArtifactError("Approved observation metadata is invalid.") from error
    if not isinstance(value, dict):
        raise ResearchArtifactError("Approved observation metadata has an invalid structure.")
    return value


def _parse_observation_date(value: Any) -> date | None:
    if not isinstance(value, str) or not value:
        return None
    for pattern in ("%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(value, pattern).date()
        except ValueError:
            continue
    return None


def _key(observation_date: date | None, market: Any, variety: Any) -> tuple[str, str, str]:
    return (observation_date.isoformat() if observation_date else "", str(market or ""), str(variety or ""))


def available_districts(*, project_root: Path | None = None) -> list[dict[str, Any]]:
    """List only source-controlled district datasets, with availability status."""
    root = Path(project_root or settings.PROJECT_ROOT).resolve() / "research" / "west_bengal"
    result = []
    for district, source in PILOTS.items():
        required = (source["summary"], source["manifest"], source["history"], source["conflicts"], source["qualification"])
        available = all(_approved_path(root, relative).is_file() for relative in required)
        result.append({"district": district, "crop": "Onion", "available": available})
    return result


@lru_cache(maxsize=6)
def _load_dataset_cached(research_root_text: str, district: str) -> dict[str, Any]:
    if district not in PILOTS:
        raise ResearchArtifactError("Unsupported research district.")
    root = Path(research_root_text).resolve()
    source = PILOTS[district]
    summary = _read_json(root, source["summary"])
    manifest = _read_json(root, source["manifest"])
    summary_filters = summary.get("filters", {})
    summary_district = summary.get("district") or (summary_filters.get("district") if isinstance(summary_filters, dict) else None)
    summary_crop = summary.get("crop") or (summary_filters.get("commodity") if isinstance(summary_filters, dict) else None)
    if summary_district != district or str(summary_crop or "").casefold() != "onion":
        raise ResearchArtifactError("Research observation metadata does not match the selected district.")
    filters = manifest.get("filters")
    if not isinstance(filters, dict) or filters.get("district") != district or str(filters.get("commodity", "")).casefold() != "onion":
        raise ResearchArtifactError("Research collection manifest does not match the selected district.")

    history = _read_csv(root, source["history"], {"Arrival_Date", "District", "Commodity", "Market", "Variety", "Grade", "Min_Price", "Max_Price", "Modal_Price"})
    conflict_rows = _read_csv(root, source["conflicts"], {"Market", "Variety"})
    qualifications = _read_csv(root, source["qualification"], {"market_exact", "variety_exact", "descriptive_ready"})
    conflict_counts: Counter[tuple[str, str, str]] = Counter()
    for row in conflict_rows:
        raw_date = row.get("arrival_date_iso") or row.get("arrival_date_exact") or row.get("arrival_date") or row.get("Arrival_Date")
        conflict_date = _parse_observation_date(raw_date)
        conflict_key = _key(conflict_date, row.get("market_exact") or row.get("Market"), row.get("variety_exact") or row.get("Variety"))
        if conflict_key[0] and conflict_key[1] and conflict_key[2]:
            conflict_counts[conflict_key] += 1

    qualification_status: dict[tuple[str, str], str] = {}
    for row in qualifications:
        if row.get("market_exact") and row.get("variety_exact"):
            key = (row["market_exact"], row["variety_exact"])
            qualification_status[key] = "historical_visualization_eligible" if str(row.get("descriptive_ready", "")).casefold() == "true" else "historical_visualization_ineligible"
    qualified_series = {key for key, value in qualification_status.items() if value == "historical_visualization_eligible"}

    clean_records = []
    for row in history:
        observation_date = _parse_observation_date(row.get("arrival_date_iso") or row.get("Arrival_Date"))
        market, variety = row.get("Market", ""), row.get("Variety", "")
        if row.get("District") != district or str(row.get("Commodity", "")).casefold() != "onion":
            raise ResearchArtifactError("Historical observations contain a district or crop mismatch.")
        row_key = _key(observation_date, market, variety)
        conflict_count = conflict_counts.get(row_key, 0)
        clean_records.append({
            "observation_date": observation_date,
            "arrival_date": row.get("Arrival_Date") or None,
            "district": row.get("District") or None,
            "market": market or None,
            "commodity": row.get("Commodity") or None,
            "variety": variety or None,
            "grade": row.get("Grade") or None,
            "min_price": row.get("Min_Price") or None,
            "max_price": row.get("Max_Price") or None,
            "modal_price": row.get("Modal_Price") or None,
            "price_unit": PRICE_UNIT,
            "record_type": "exact_deduplicated_source_record",
            "conflict_status": "conflicted" if conflict_count else "conflict_free",
            "conflict_variant_count": conflict_count,
            "series_qualification": qualification_status.get((market, variety), "not_assessed"),
            "_key": row_key,
            "_market": market,
            "_variety": variety,
            "_commodity": row.get("Commodity", ""),
            "_min": row.get("Min_Price_numeric") or row.get("Min_Price"),
            "_modal": row.get("Modal_Price_numeric") or row.get("Modal_Price"),
            "_max": row.get("Max_Price_numeric") or row.get("Max_Price"),
            "_qualified": (market, variety) in qualified_series,
        })

    # The curated history retains every exact-deduplicated variant. Every conflict key
    # must match its variant rows so no conflicting record can appear conflict-free.
    history_conflict_keys = {_key(row["observation_date"], row["_market"], row["_variety"]) for row in clean_records if row["conflict_status"] == "conflicted"}
    if history_conflict_keys != set(conflict_counts):
        raise ResearchArtifactError("Conflict audit keys do not match the curated observation dataset.")

    manifest_pages = manifest.get("pages")
    if not isinstance(manifest_pages, list) or not manifest_pages or len(manifest_pages) > MAX_PAGE_FILES:
        raise ResearchArtifactError("Collection manifest page list is unavailable or invalid.")
    source_records = []
    source_root = source["directory"]
    for page in manifest_pages:
        if not isinstance(page, dict):
            raise ResearchArtifactError("Collection manifest contains an invalid page record.")
        page_path_value = page.get("snapshot_path") or page.get("file")
        if not isinstance(page_path_value, str) or Path(page_path_value).is_absolute() or ".." in Path(page_path_value).parts:
            raise ResearchArtifactError("Collection manifest contains an invalid snapshot path.")
        relative_path = f"{source_root}/{page_path_value}"
        page_path = _approved_path(root, relative_path)
        if page_path.suffix != ".json" or not page_path.is_file() or page_path.stat().st_size > MAX_JSON_BYTES:
            raise ResearchArtifactError("An approved source snapshot page is unavailable or invalid.")
        raw_bytes = page_path.read_bytes()
        expected_hash = page.get("snapshot_sha256") or page.get("sha256")
        if not isinstance(expected_hash, str) or hashlib.sha256(raw_bytes).hexdigest() != expected_hash:
            raise ResearchArtifactError("An approved source snapshot failed its manifest hash check.")
        try:
            payload = json.loads(raw_bytes)
        except (UnicodeError, json.JSONDecodeError) as error:
            raise ResearchArtifactError("An approved source snapshot page is invalid.") from error
        records = payload.get("records") if isinstance(payload, dict) else None
        returned_count = page.get("returned_records", page.get("returned"))
        if not isinstance(returned_count, int) or isinstance(returned_count, bool) or returned_count < 0 or not isinstance(records, list) or len(records) != returned_count:
            raise ResearchArtifactError("An approved source snapshot page does not match its manifest count.")
        for row in records:
            if not isinstance(row, dict):
                raise ResearchArtifactError("An approved source snapshot contains a malformed record.")
            if row.get("District") != district or str(row.get("Commodity", "")).casefold() != "onion":
                continue
            source_records.append({
                "date": _parse_observation_date(row.get("Arrival_Date")),
                "commodity": row.get("Commodity"),
                "market": row.get("Market"),
                "variety": row.get("Variety"),
                "_source_row": row,
            })

    reported_source_count = manifest.get("collected_records", manifest.get("records_retrieved", summary.get("records_collected")))
    if not isinstance(reported_source_count, int) or isinstance(reported_source_count, bool) or reported_source_count < 0 or reported_source_count != len(source_records):
        raise ResearchArtifactError("Retrieved source record count does not match its approved manifest.")
    summary_count = summary.get("unique_observations_after_exact_deduplication", summary.get("unique_records_after_exact_deduplication"))
    if not isinstance(summary_count, int) or isinstance(summary_count, bool) or summary_count < 0 or summary_count != len(clean_records):
        raise ResearchArtifactError("Deduplicated observations do not match the approved pilot summary.")
    quality = summary.get("quality", {})
    expected_conflicts = summary.get("conflicting_observation_keys")
    if expected_conflicts is None and isinstance(quality, dict):
        expected_conflicts = quality.get("conflicting_observation_keys")
    if expected_conflicts is not None and (not isinstance(expected_conflicts, int) or isinstance(expected_conflicts, bool) or expected_conflicts < 0 or expected_conflicts != len(conflict_counts)):
        raise ResearchArtifactError("Conflict key count does not match the approved pilot summary.")
    expected_duplicates = summary.get("exact_duplicate_rows")
    if expected_duplicates is None and isinstance(quality, dict):
        expected_duplicates = quality.get("exact_duplicate_extra_rows")
    if expected_duplicates is not None and (not isinstance(expected_duplicates, int) or isinstance(expected_duplicates, bool) or expected_duplicates < 0 or reported_source_count - len(clean_records) != expected_duplicates):
        raise ResearchArtifactError("Exact duplicate count does not match the approved pilot summary.")
    retrieved_at = manifest.get("acquisition_completed_at_utc") or manifest.get("retrieval_date_utc")
    return {
        "district": district,
        "summary": summary,
        "manifest": manifest,
        "retrieved_at": retrieved_at,
        "source_records": source_records,
        "observations": clean_records,
        "conflict_counts": conflict_counts,
        "qualified_series": qualified_series,
        "qualification_status": qualification_status,
    }


def load_research_dataset(district: str, *, project_root: Path | None = None) -> dict[str, Any]:
    research_root = Path(project_root or settings.PROJECT_ROOT).resolve() / "research" / "west_bengal"
    return _load_dataset_cached(str(research_root), district)


def _valid_price_triplet(row: dict[str, Any]) -> tuple[float, float, float] | None:
    values = []
    for field in ("_min", "_modal", "_max"):
        try:
            value = float(row[field])
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value) or value <= 0:
            return None
        values.append(value)
    return tuple(values) if values[0] <= values[1] <= values[2] else None


def build_observation_explorer(
    *, district: str | None = None, commodity: str | None = None, market: str | None = None,
    variety: str | None = None, start_date: date | None = None, end_date: date | None = None,
    page: int = 1, page_size: int = 50, project_root: Path | None = None,
) -> dict[str, Any]:
    districts = available_districts(project_root=project_root)
    empty = {
        "districts": districts, "district": None, "selected_filters": None,
        "options": {"commodities": [], "markets": [], "varieties": []},
        "source_metadata": None, "summary": None,
        "pagination": {"page": 1, "page_size": page_size, "total_records": 0, "total_pages": 0},
        "observations": [], "chart": {"available": False, "reason": "Select a district to inspect observations.", "metric": "Modal price", "price_unit": PRICE_UNIT, "records": []},
    }
    if district is None:
        return empty
    dataset = load_research_dataset(district, project_root=project_root)
    all_rows = dataset["observations"]
    commodities = sorted({str(row["_commodity"]) for row in all_rows if row["_commodity"]})
    if commodity is not None and commodity not in commodities:
        raise ValueError("The selected commodity is not present in this district dataset.")
    relevant_for_market = [row for row in all_rows if commodity is None or row["_commodity"] == commodity]
    markets = sorted({str(row["_market"]) for row in relevant_for_market if row["_market"]})
    if market is not None and market not in markets:
        raise ValueError("The selected exact market label is not present for this commodity and district.")
    relevant_for_variety = [row for row in relevant_for_market if market is None or row["_market"] == market]
    varieties = sorted({str(row["_variety"]) for row in relevant_for_variety if row["_variety"]})
    if variety is not None and variety not in varieties:
        raise ValueError("The selected exact variety label is not present for these filters.")

    def matches(row: dict[str, Any]) -> bool:
        if commodity is not None and row["_commodity"] != commodity:
            return False
        if market is not None and row["_market"] != market:
            return False
        if variety is not None and row["_variety"] != variety:
            return False
        observation_date = row["observation_date"]
        if start_date and (observation_date is None or observation_date < start_date):
            return False
        if end_date and (observation_date is None or observation_date > end_date):
            return False
        return True

    filtered_rows = [row for row in all_rows if matches(row)]
    filtered_rows.sort(key=lambda row: (row["observation_date"] or date.min, row["_market"], row["_variety"], row["_modal"] or ""))
    filtered_sources = [row for row in dataset["source_records"] if
        (commodity is None or row["commodity"] == commodity)
        and (market is None or row["market"] == market)
        and (variety is None or row["variety"] == variety)
        and (not start_date or (row["date"] is not None and row["date"] >= start_date))
        and (not end_date or (row["date"] is not None and row["date"] <= end_date))]

    conflict_keys = {row["_key"] for row in filtered_rows if row["conflict_status"] == "conflicted"}
    dates = [row["observation_date"] for row in filtered_rows if row["observation_date"] is not None]
    eligible_for_average = [row for row in filtered_rows if row["_qualified"] and row["conflict_status"] == "conflict_free" and _valid_price_triplet(row)]
    average = round(sum(float(row["_modal"]) for row in eligible_for_average) / len(eligible_for_average), 2) if eligible_for_average else None

    total_records = len(filtered_rows)
    total_pages = math.ceil(total_records / page_size) if total_records else 0
    offset = (page - 1) * page_size
    page_rows = filtered_rows[offset:offset + page_size]
    observations = [{key: value for key, value in row.items() if not key.startswith("_") and key != "observation_date"} | {
        "observation_date": row["observation_date"].isoformat() if row["observation_date"] else None,
    } for row in page_rows]

    exact_series = market is not None and variety is not None
    chart_rows = []
    chart_reason = "Choose one exact market and variety to keep chart identities separate."
    chart_available = False
    if exact_series:
        exact_rows = [row for row in filtered_rows if row["conflict_status"] == "conflict_free" and _valid_price_triplet(row)]
        if len(exact_rows) <= MAX_CHART_POINTS:
            chart_rows = [{
                "date": row["observation_date"].isoformat(),
                "modal_price": float(row["_modal"]),
                "market": row["_market"], "variety": row["_variety"],
            } for row in exact_rows if row["observation_date"] is not None]
            chart_available = bool(chart_rows)
            chart_reason = None if chart_available else "No conflict-free, valid observations are available for this exact series and date range."
        else:
            chart_reason = "This exact series exceeds the chart point limit. Narrow the date range to display it safely."

    manifest_filters = dataset["manifest"].get("filters", {})
    summary = dataset["summary"]
    return {
        "districts": districts,
        "district": district,
        "selected_filters": {"commodity": commodity, "market": market, "variety": variety,
                             "start_date": start_date.isoformat() if start_date else None,
                             "end_date": end_date.isoformat() if end_date else None},
        "options": {"commodities": commodities, "markets": markets, "varieties": varieties},
        "source_metadata": {
            "source": summary.get("source", dataset["manifest"].get("source", "Data.gov.in / AGMARKNET")),
            "resource_id": dataset["manifest"].get("resource_id"),
            "retrieved_at": dataset["retrieved_at"],
            "source_filter_district": manifest_filters.get("district"),
            "source_filter_commodity": manifest_filters.get("commodity"),
            "price_unit": PRICE_UNIT,
            "display_population": "Exact-deduplicated historical observation records, including every retained conflict variant.",
            "raw_population": "Source record count includes exact duplicate records from the verified page snapshots.",
        },
        "summary": {
            "total_source_records": len(filtered_sources),
            "unique_observations_after_exact_deduplication": total_records,
            "conflicting_observation_count": len(conflict_keys),
            "market_count": len({row["_market"] for row in filtered_rows if row["_market"]}),
            "variety_count": len({row["_variety"] for row in filtered_rows if row["_variety"]}),
            "earliest_observation_date": min(dates).isoformat() if dates else None,
            "latest_observation_date": max(dates).isoformat() if dates else None,
            "average_modal_price": average,
            "average_modal_price_observation_count": len(eligible_for_average),
            "average_modal_price_population": "Conflict-free observations from exact series passing the historical visualization screen, with finite positive prices and minimum ≤ modal ≤ maximum.",
            "price_unit": PRICE_UNIT,
        },
        "pagination": {"page": page, "page_size": page_size, "total_records": total_records, "total_pages": total_pages},
        "observations": observations,
        "chart": {"available": chart_available, "reason": chart_reason, "metric": "Modal price", "price_unit": PRICE_UNIT, "records": chart_rows},
    }


def clear_observation_dataset_cache() -> None:
    _load_dataset_cached.cache_clear()
