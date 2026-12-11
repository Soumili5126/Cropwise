"""Research-only Data.gov.in collection and quality audit for a district/crop pilot."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any

import pandas as pd

from ml_engine.agriculture.geography_audit import RESEARCH_DIR
from ml_engine.data_collection.api_client import DataGovAPIClient
from ml_engine.data_collection.config import APIConfig

PILOT_DIR = RESEARCH_DIR / "pilots" / "nadia_onion"
KEY_FIELDS = ("Arrival_Date", "Market", "Variety")
PRICE_FIELDS = ("Min_Price", "Modal_Price", "Max_Price")


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        json.dump(payload, f, ensure_ascii=False, sort_keys=True)
        f.write("\n")
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        frame.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _parse_date(value: Any) -> date | None:
    for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(str(value).strip(), fmt).date()
        except (ValueError, TypeError):
            pass
    return None


def collect_pilot(
    *, config: APIConfig | None = None, output_dir: Path = PILOT_DIR,
    client: DataGovAPIClient | None = None, page_size: int = 100,
) -> dict[str, Any]:
    """Collect every page; raw page payloads are retained before normalized publishing."""
    if page_size < 1 or page_size > 1000:
        raise ValueError("page_size must be between 1 and 1000")
    active = client or DataGovAPIClient(config or APIConfig.from_env())
    filters = {"state": "West Bengal", "district": "Nadia", "commodity": "Onion"}
    raw_dir = Path(output_dir) / "raw" / "pages"
    raw_dir.mkdir(parents=True, exist_ok=True)
    collected: list[dict[str, Any]] = []
    pages: list[dict[str, Any]] = []
    offset, total = 0, None
    while total is None or offset < total:
        page_path = raw_dir / f"page_{offset:08d}.json"
        if page_path.is_file():
            payload = json.loads(page_path.read_text(encoding="utf-8"))
        else:
            for attempt in range(6):
                try:
                    payload = active.fetch_page(offset, page_size, filters)
                    time.sleep(1.0)  # stay below common per-minute OGD throttles
                    break
                except Exception as exc:
                    if "429" not in str(exc) or attempt == 5:
                        raise
                    time.sleep(min(60, 15 * (attempt + 1)))
        rows = payload["records"]
        if total is None:
            total = int(payload.get("total", len(rows)))
        if not rows and offset < total:
            raise RuntimeError(f"Source pagination stopped early at offset {offset} of {total}.")
        if not page_path.is_file():
            _atomic_json(page_path, payload)
        pages.append({"offset": offset, "limit": int(payload.get("limit", page_size)), "returned": len(rows), "file": str(page_path.relative_to(output_dir)), "sha256": hashlib.sha256(page_path.read_bytes()).hexdigest(), "stored_at_utc": datetime.fromtimestamp(page_path.stat().st_mtime, timezone.utc).isoformat()})
        collected.extend(rows)
        offset += len(rows)
        if not rows:
            break
    if total is None or len(collected) != total:
        raise RuntimeError(f"Collected {len(collected)} rows; API reported {total}.")
    manifest = {
        "source": "Data.gov.in / AGMARKNET", "resource_id": active.config.resource_id,
        "filters": filters, "acquisition_started_at_utc": min(p["stored_at_utc"] for p in pages),
        "acquisition_completed_at_utc": max(p["stored_at_utc"] for p in pages),
        "manifest_generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reported_total": total, "collected_records": len(collected), "page_size": page_size,
        "pages": pages,
    }
    _atomic_json(Path(output_dir) / "collection_manifest.json", manifest)
    publish_pilot_records(collected, output_dir=output_dir, manifest=manifest)
    return manifest


def publish_pilot_records(records: list[dict[str, Any]], *, output_dir: Path = PILOT_DIR, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Publish normalized unique observations and quality reports only under research/pilots."""
    canonical: dict[str, dict[str, Any]] = {}
    duplicate_counts: Counter[str] = Counter()
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    observation_keys: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for source_row in records:
        row = {str(k): v for k, v in source_row.items()}
        fingerprint = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        digest = hashlib.sha256(fingerprint.encode()).hexdigest()
        duplicate_counts[digest] += 1
        canonical[digest] = row
        observation_key = tuple(str(row.get(k, "")).strip() for k in KEY_FIELDS)
        observation_keys[observation_key].append(row)
        grouped[(observation_key[1], observation_key[2])].append(row)
    unique = list(canonical.values())
    observations = pd.DataFrame(unique)
    if not observations.empty:
        observations["arrival_date_iso"] = observations["Arrival_Date"].map(lambda x: (_parse_date(x) or "").isoformat() if _parse_date(x) else "")
        for field in PRICE_FIELDS:
            observations[field + "_numeric"] = pd.to_numeric(observations.get(field), errors="coerce")
    _atomic_csv(Path(output_dir) / "historical_observations.csv", observations)

    dupe_rows, conflict_rows, series_rows = [], [], []
    as_of = date.today()
    for digest, count in duplicate_counts.items():
        if count > 1:
            dupe_rows.append({"sha256": digest, "exact_duplicate_count": count, **canonical[digest]})
    conflicting_keys = {key for key, rows in observation_keys.items() if len({json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows}) > 1}
    for key, group in sorted(grouped.items()):
        exact_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in group:
            exact_groups[json.dumps(row, sort_keys=True, ensure_ascii=False)].append(row)
        distinct = [rows[0] for rows in exact_groups.values()]
        dates = sorted(d for d in (_parse_date(r.get("Arrival_Date")) for r in distinct) if d)
        values = {field: [pd.to_numeric(pd.Series([r.get(field)]), errors="coerce").iloc[0] for r in distinct] for field in PRICE_FIELDS}
        valid_prices = all(pd.notna(values[field]).all() for field in PRICE_FIELDS)
        order_ok = bool(valid_prices and all(a <= b <= c for a, b, c in zip(values["Min_Price"], values["Modal_Price"], values["Max_Price"])))
        distinct_dates = sorted(set(dates))
        gaps = [(b - a).days - 1 for a, b in zip(distinct_dates, distinct_dates[1:]) if (b - a).days > 1]
        gap_intervals = [
            f"{(a + timedelta(days=1)).isoformat()}..{(b - timedelta(days=1)).isoformat()} ({(b - a).days - 1} days)"
            for a, b in zip(distinct_dates, distinct_dates[1:]) if (b - a).days > 1
        ]
        latest = max(dates) if dates else None
        span = (max(dates) - min(dates)).days + 1 if dates else 0
        observed_weeks = len({d.isocalendar()[:2] for d in distinct_dates})
        calendar_weeks = len({d.isocalendar()[:2] for d in pd.date_range(min(dates), max(dates), freq="D").date}) if dates else 0
        conflict_count = sum(1 for conflict_key in conflicting_keys if conflict_key[1:] == key)
        days_since = (as_of - latest).days if latest else None
        series_rows.append({
            "state": "West Bengal", "district": "Nadia", "crop": "onion", "market_exact": key[0], "variety_exact": key[1],
            "observation_count": len(group), "unique_observation_count": len(distinct), "exact_duplicate_rows": len(group) - len(distinct),
            "invalid_observation_dates": sum(_parse_date(r.get("Arrival_Date")) is None for r in group),
            "first_observation_date": min(dates).isoformat() if dates else "", "latest_observation_date": latest.isoformat() if latest else "",
            "distinct_observation_dates": len(distinct_dates), "missing_intervals_days": ";".join(map(str, gaps)),
            "missing_date_intervals": ";".join(gap_intervals),
            "conflicting_observation_keys": conflict_count,
            "valid_modal_price_rows": sum(
                pd.notna(pd.to_numeric(pd.Series([r.get("Modal_Price")]), errors="coerce")).iloc[0]
                and float(pd.to_numeric(pd.Series([r.get("Modal_Price")]), errors="coerce").iloc[0]) > 0
                for r in distinct
            ),
            "min_modal_max_consistent": order_ok, "min_price_low": min(values["Min_Price"]) if valid_prices else "",
            "modal_price_low": min(values["Modal_Price"]) if valid_prices else "", "modal_price_high": max(values["Modal_Price"]) if valid_prices else "",
            "max_price_high": max(values["Max_Price"]) if valid_prices else "", "days_since_latest": days_since if days_since is not None else "",
            "freshness_status": "fresh_within_14_days" if days_since is not None and days_since <= 14 else "stale_or_no_valid_date",
            "history_span_days": span, "observed_calendar_weeks": observed_weeks, "calendar_weeks_in_span": calendar_weeks,
            "observed_week_coverage_ratio": round(observed_weeks / calendar_weeks, 4) if calendar_weeks else 0,
            "continuity_status": (
                "insufficient_history" if span < 365 else
                "observed_weekly_coverage_meets_pilot_gate" if observed_weeks / calendar_weeks >= 0.5 and not conflict_count and order_ok else
                "gaps_or_conflicts_require_review"
            ) if dates and calendar_weeks else "invalid_dates",
        })
    for conflict_key in sorted(conflicting_keys):
        rows = observation_keys[conflict_key]
        variants = {json.dumps(row, sort_keys=True, ensure_ascii=False): row for row in rows}
        for row in variants.values():
            conflict_rows.append({
                "arrival_date": conflict_key[0], "market_exact": conflict_key[1],
                "variety_exact": conflict_key[2], "conflict_record_count": len(variants), **row,
            })
    _atomic_csv(Path(output_dir) / "exact_series_audit.csv", pd.DataFrame(series_rows))
    _atomic_csv(Path(output_dir) / "exact_duplicate_records.csv", pd.DataFrame(dupe_rows))
    _atomic_csv(Path(output_dir) / "conflicting_observations.csv", pd.DataFrame(conflict_rows))
    write_production_validation(output_dir=output_dir)
    write_agricultural_blocks(output_dir=output_dir)
    assessment = assess_readiness(series_rows, production_available=True, weather_mapped=False)
    _atomic_json(Path(output_dir) / "readiness.json", assessment)
    summary = {
        "as_of_date": date.today().isoformat(), "source": "Data.gov.in / AGMARKNET",
        "filters": {"state": "West Bengal", "district": "Nadia", "commodity": "Onion"},
        "source_reported_rows": (manifest or {}).get("reported_total", len(records)),
        "records_collected": len(records), "unique_records_after_exact_deduplication": len(unique),
        "exact_duplicate_rows": len(records) - len(unique), "exact_market_variety_series": len(series_rows),
        "conflicting_observation_keys": sum(int(s["conflicting_observation_keys"]) for s in series_rows),
        "valid_date_range": {
            "first": min((s["first_observation_date"] for s in series_rows if s["first_observation_date"]), default=""),
            "latest": max((s["latest_observation_date"] for s in series_rows if s["latest_observation_date"]), default=""),
        },
        "exact_markets": sorted({s["market_exact"] for s in series_rows}),
        "exact_varieties": sorted({s["variety_exact"] for s in series_rows}),
        "series_with_valid_min_modal_max_order": sum(bool(s["min_modal_max_consistent"]) for s in series_rows),
        "series_requiring_continuity_review": sum(s["continuity_status"] != "observed_weekly_coverage_meets_pilot_gate" for s in series_rows),
        "readiness": assessment,
    }
    _atomic_json(Path(output_dir) / "pilot_summary.json", summary)
    return {"records_received": len(records), "unique_records": len(unique), "exact_duplicate_rows": len(records) - len(unique), "series_count": len(series_rows), "conflicting_observation_rows": len(conflict_rows), "readiness": assessment}


def write_production_validation(*, output_dir: Path = PILOT_DIR, source_path: Path | None = None) -> pd.DataFrame:
    """Copy Nadia/onion source estimates with provenance and explicit verification caveats."""
    source = source_path or (RESEARCH_DIR / "district_crop_production.csv")
    with Path(source).open(encoding="utf-8-sig", newline="") as f:
        source_rows = list(csv.DictReader(f))
    rows = []
    for row in source_rows:
        if row.get("district") != "Nadia" or row.get("crop", "").casefold() != "onion":
            continue
        page_reference = "PDF page 10" if row["estimate_year"] == "2021-22" else "PDF page 5"
        rows.append({
            "state": row["state"], "district": row["district"], "source_district_label": row["district_name_as_reported"],
            "crop": row["crop"], "reporting_year": row["estimate_year"], "estimate_type": row["estimate_type"],
            "area": row["area_thousand_hectares"], "area_unit_original": "thousand hectares",
            "production": row["production_thousand_tonnes"], "production_unit_original": "thousand tonnes",
            "yield": "", "source_id": row["source_id"], "source_document": row["source_url"],
            "source_table_reference": f"Onion district-wise Final Estimate table; {page_reference}; Nadia row",
            "verification_status": "verified_against_official_pdf_table_and_page",
            "transcription_status": row["transcription_status"],
        })
    columns = ["state", "district", "source_district_label", "crop", "reporting_year", "estimate_type", "area", "area_unit_original", "production", "production_unit_original", "yield", "source_id", "source_document", "source_table_reference", "verification_status", "transcription_status"]
    frame = pd.DataFrame(rows, columns=columns)
    _atomic_csv(Path(output_dir) / "production_validation.csv", frame)
    return frame


def write_agricultural_blocks(*, output_dir: Path = PILOT_DIR) -> pd.DataFrame:
    """Record official onion-growing block names without fabricating field coordinates."""
    blocks = ["Karimpur-I", "Chapra", "Krishnaganj", "Nakashipara", "Krishnagar-I"]
    frame = pd.DataFrame([{
        "state": "West Bengal", "district": "Nadia", "crop": "onion", "block_name_as_reported": block,
        "source_document": "https://wbfpih.wb.gov.in/assets/user_uploads/directorate_fpi/431498314_1484834249.pdf",
        "source_reference": "Food Processing Industries Survey, Nadia, onion top-five-growing-block map; PDF page 12; source: Office of District Horticulture Officer, Nadia",
        "source_vintage_status": "survey vintage not established; historical indicative evidence only",
        "individual_block_rank": "not transcribed", "agricultural_location_status": "named_top_five_growing_block",
        "latitude": "", "longitude": "", "weather_reference_status": "unmapped_no_verified_block_centroid_or_field_location",
    } for block in blocks])
    _atomic_csv(Path(output_dir) / "agricultural_blocks.csv", frame)
    return frame


def assess_readiness(series: list[dict[str, Any]], *, production_available: bool, weather_mapped: bool) -> dict[str, Any]:
    observations = sum(int(s["unique_observation_count"]) for s in series)
    continuity = bool(series) and all(
        s["history_span_days"] >= 365 and s["min_modal_max_consistent"]
        and s.get("observed_week_coverage_ratio", 0) >= 0.5
        and s.get("conflicting_observation_keys", 0) == 0
        for s in series
    )
    status = "data_collected" if observations else "research_candidate"
    if observations and continuity:
        status = "data_validated"
    if observations and continuity and production_available and weather_mapped:
        status = "eligible_for_experimental_analysis"
    # Model experimentation additionally needs a specified series/horizon and validated continuity.
    model_ready = False
    return {"district": "Nadia", "crop": "onion", "status": status, "record_count": observations,
            "production_statistics_available": production_available, "historical_price_continuity_sufficient": continuity,
            "weather_location_mapped": weather_mapped, "market_identity_preserved": True,
            "observation_volume_alone_confers_readiness": False, "forecast_horizon_suitability": "not_assessed",
            "eligible_for_model_experimentation": model_ready,
            "reason": "Weather location and forecast-horizon suitability are not verified; collection volume alone cannot establish model readiness."}
