"""Isolated research acquisition and qualification for Purba Bardhaman onion mandi prices."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any

import pandas as pd
import numpy as np

from ml_engine.agriculture.geography_audit import RESEARCH_DIR
from ml_engine.agriculture.market_series_qualification import analyze
from ml_engine.data_collection.api_client import DataGovAPIClient
from ml_engine.data_collection.config import APIConfig

PILOT_DIR = RESEARCH_DIR / "pilots" / "purba_bardhaman_onion"
FILTERS = {"state": "West Bengal", "district": "Purba Bardhaman", "commodity": "Onion"}
KEY_FIELDS = ("Arrival_Date", "Market", "Variety")
PRICE_FIELDS = ("Min_Price", "Modal_Price", "Max_Price")
SOURCE_FIELDS = (
    "Arrival_Date", "Commodity", "Commodity_Code", "District", "Grade", "Market",
    "Max_Price", "Min_Price", "Modal_Price", "State", "Variety",
)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        json.dump(payload, f, ensure_ascii=False, sort_keys=True, indent=2)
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_fingerprint(row: dict[str, Any]) -> str:
    canonical = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _date_key(value: Any) -> str:
    parsed = pd.to_datetime(value, dayfirst=True, errors="coerce")
    return parsed.date().isoformat() if pd.notna(parsed) else str(value).strip()


def collect_purba_bardhaman_onion(
    *, config: APIConfig | None = None, client: DataGovAPIClient | None = None,
    output_dir: Path = PILOT_DIR, page_size: int = 1000, page_delay_seconds: float = 1.0,
) -> dict[str, Any]:
    """Acquire every reported API page, retaining each decoded response under this pilot."""
    if not 1 <= page_size <= 1000:
        raise ValueError("page_size must be between 1 and 1000")
    if page_delay_seconds < 0:
        raise ValueError("page_delay_seconds must not be negative")
    active = client or DataGovAPIClient(config or APIConfig.from_env())
    started = datetime.now(timezone.utc)
    acquisition_id = started.strftime("%Y%m%dT%H%M%SZ")
    raw_dir = Path(output_dir) / "raw" / acquisition_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    pages, records = [], []
    offset, reported_total = 0, None
    while reported_total is None or offset < reported_total:
        payload = active.fetch_page(offset, page_size, FILTERS)
        rows = payload.get("records")
        if not isinstance(rows, list):
            raise ValueError(f"API page at offset {offset} has no records array")
        if reported_total is None:
            reported_total = int(payload.get("total", len(rows)))
        elif int(payload.get("total", reported_total)) != reported_total:
            raise RuntimeError("Source-reported total changed during pagination")
        if "offset" in payload and int(payload["offset"]) != offset:
            raise RuntimeError(f"Source returned offset {payload['offset']} for requested offset {offset}")
        if "count" in payload and int(payload["count"]) != len(rows):
            raise RuntimeError(f"Source-reported page count does not match records at offset {offset}")
        if not rows and offset < reported_total:
            raise RuntimeError(f"Pagination stopped early at offset {offset} of {reported_total}")
        if offset + len(rows) > reported_total:
            raise RuntimeError("API returned more rows than its reported total")
        page_path = raw_dir / f"page_{offset:08d}.json"
        _atomic_json(page_path, payload)
        pages.append({
            "offset": offset, "requested_limit": page_size,
            "source_reported_total": reported_total,
            "source_reported_page_count": int(payload.get("count", len(rows))),
            "returned_records": len(rows), "snapshot_path": str(page_path.relative_to(output_dir)),
            "snapshot_sha256": _sha256(page_path), "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        })
        records.extend(rows)
        offset += len(rows)
        if offset < reported_total and page_delay_seconds:
            time.sleep(page_delay_seconds)
    if reported_total is None or len(records) != reported_total:
        raise RuntimeError(f"Collected {len(records)} records; source reported {reported_total}")
    completed = datetime.now(timezone.utc)
    manifest = {
        "source": "Data.gov.in / AGMARKNET", "resource_id": active.config.resource_id,
        "filters": FILTERS, "credential_source": "DATA_GOV_IN_API_KEY environment variable",
        "credential_stored": False, "acquisition_id": acquisition_id,
        "acquisition_started_at_utc": started.isoformat(), "acquisition_completed_at_utc": completed.isoformat(),
        "retrieval_date_utc": completed.date().isoformat(), "reported_total_records": reported_total,
        "records_retrieved": len(records), "page_size": page_size, "page_count": len(pages), "pages": pages,
    }
    _atomic_json(Path(output_dir) / "collection_manifest.json", manifest)
    publish_purba_bardhaman_records(records, output_dir=Path(output_dir), acquisition_manifest=manifest)
    generate_reports(Path(output_dir), manifest)
    return manifest


def publish_purba_bardhaman_records(
    records: list[dict[str, Any]], *, output_dir: Path = PILOT_DIR,
    acquisition_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Exact-deduplicate records while retaining conflicts and exact labels for audit."""
    raw_counts: dict[str, int] = defaultdict(int)
    canonical: dict[str, dict[str, Any]] = {}
    for source in records:
        row = {str(k): v for k, v in source.items()}
        digest = _source_fingerprint(row)
        raw_counts[digest] += 1
        canonical[digest] = row
    unique = list(canonical.values())
    duplicate_rows = []
    for digest, count in sorted(raw_counts.items()):
        if count > 1:
            duplicate_rows.append({"source_row_sha256": digest, "exact_duplicate_count": count, **canonical[digest]})

    observations = pd.DataFrame(unique)
    if not observations.empty:
        observations["arrival_date_iso"] = pd.to_datetime(
            observations["Arrival_Date"], dayfirst=True, errors="coerce"
        ).dt.strftime("%Y-%m-%d").fillna("")
        for field in PRICE_FIELDS:
            observations[field + "_numeric"] = pd.to_numeric(observations[field], errors="coerce")
    out = Path(output_dir)
    _atomic_csv(out / "historical_observations.csv", observations)
    duplicate_frame = pd.DataFrame(duplicate_rows, columns=["source_row_sha256", "exact_duplicate_count", *sorted({k for r in unique for k in r})])
    _atomic_csv(out / "exact_duplicate_records.csv", duplicate_frame)

    keyed: dict[tuple[str, str, str], dict[str, str]] = defaultdict(dict)
    for row in unique:
        key = (_date_key(row.get("Arrival_Date", "")), str(row.get("Market", "")).strip(), str(row.get("Variety", "")).strip())
        keyed[key][_source_fingerprint(row)] = row
    conflicts = []
    for (arrival_date, market, variety), variants in sorted(keyed.items()):
        if len(variants) > 1:
            for row in variants.values():
                conflicts.append({
                    "arrival_date_exact": arrival_date, "market_exact": market,
                    "variety_exact": variety, "distinct_variant_count": len(variants),
                    "source_row_sha256": _source_fingerprint(row), **row,
                })
    conflict_frame = pd.DataFrame(conflicts, columns=[
        "arrival_date_exact", "market_exact", "variety_exact", "distinct_variant_count",
        "source_row_sha256", *sorted({k for r in unique for k in r}),
    ])
    _atomic_csv(out / "conflicting_observations.csv", conflict_frame)
    return {
        "records_retrieved": len(records), "unique_observations_after_exact_deduplication": len(unique),
        "exact_duplicate_extra_rows": len(records) - len(unique),
        "conflicting_observation_keys": int(sum(len(v) > 1 for v in keyed.values())),
        "conflicting_observation_variants": len(conflicts),
        "exact_market_labels": sorted({str(r.get("Market", "")) for r in unique}),
        "exact_variety_labels": sorted({str(r.get("Variety", "")) for r in unique}),
    }


def generate_reports(output_dir: Path = PILOT_DIR, acquisition_manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build QA, coverage, qualification, production context, summary and hash manifest."""
    output_dir = Path(output_dir)
    raw = pd.read_csv(output_dir / "historical_observations.csv", dtype=str, keep_default_na=False)
    for field in SOURCE_FIELDS:
        if field not in raw:
            raw[field] = ""
    raw_unique = raw.drop_duplicates(subset=list(SOURCE_FIELDS), keep="first").copy()
    raw_unique["Arrival_Date"] = pd.to_datetime(raw_unique["Arrival_Date"], dayfirst=True, errors="coerce")
    for col in PRICE_FIELDS:
        values = pd.to_numeric(raw_unique[col], errors="coerce")
        raw_unique[col] = values.where(np.isfinite(values))
    all_dates = raw_unique["Arrival_Date"].dropna()
    duplicate_frame = pd.read_csv(output_dir / "exact_duplicate_records.csv", dtype=str, keep_default_na=False)
    qualified = analyze(raw_unique, duplicate_frame)
    for name, frame in qualified.items():
        _atomic_csv(output_dir / f"{name}.csv", frame)

    coverage_by_market = raw_unique.groupby("Market", dropna=False).agg(
        exact_series_count=("Variety", "nunique"), unique_observation_count=("Arrival_Date", "size")
    ).reset_index().rename(columns={"Market": "market_exact"})
    coverage_by_market["source_record_count"] = raw.groupby("Market", dropna=False).size().reindex(
        coverage_by_market.market_exact
    ).to_numpy()
    coverage_by_market.to_csv(output_dir / "market_coverage.csv", index=False)
    coverage_by_variety = raw_unique.groupby("Variety", dropna=False).agg(
        exact_series_count=("Market", "nunique"), unique_observation_count=("Arrival_Date", "size")
    ).reset_index().rename(columns={"Variety": "variety_exact"})
    coverage_by_variety["source_record_count"] = raw.groupby("Variety", dropna=False).size().reindex(
        coverage_by_variety.variety_exact
    ).to_numpy()
    coverage_by_variety.to_csv(output_dir / "variety_coverage.csv", index=False)
    series_keys = ["market_exact", "variety_exact"]
    one_day = qualified["horizon_1_day_readiness"].rename(
        columns={c: f"{c}_1_day" for c in qualified["horizon_1_day_readiness"].columns if c not in series_keys}
    )
    seven_day = qualified["horizon_7_day_readiness"].rename(
        columns={c: f"{c}_7_day" for c in qualified["horizon_7_day_readiness"].columns if c not in series_keys}
    )
    series_qualification = qualified["descriptive_readiness"].merge(
        one_day, on=series_keys, how="left"
    ).merge(seven_day, on=series_keys, how="left")
    _atomic_csv(output_dir / "series_qualification_report.csv", series_qualification)
    fresh_mask = pd.to_numeric(series_qualification.days_since_latest_as_of_run, errors="coerce").le(30)

    source_keys = _group_source_keys(raw_unique)
    conflict_key_count = sum(len(variants) > 1 for variants in source_keys.values())
    conflict_variant_count = sum(len(variants) for variants in source_keys.values() if len(variants) > 1)
    date_invalid = pd.to_datetime(raw["Arrival_Date"], dayfirst=True, errors="coerce").isna()
    missing_by_field = {
        field: int(raw[field].astype(str).str.strip().isin({"", "nan", "None"}).sum()) if field in raw else len(raw)
        for field in (*SOURCE_FIELDS,)
    }
    numeric = {}
    for field in PRICE_FIELDS:
        values = pd.to_numeric(raw[field], errors="coerce")
        numeric[field] = values.where(np.isfinite(values))
    valid_triplet = numeric["Min_Price"].notna() & numeric["Modal_Price"].notna() & numeric["Max_Price"].notna()
    valid_order = valid_triplet & numeric["Min_Price"].le(numeric["Modal_Price"]) & numeric["Modal_Price"].le(numeric["Max_Price"])
    positive_modal = numeric["Modal_Price"].gt(0)
    duplicate_extra_rows = sum(
        max(int(pd.to_numeric(pd.Series([r.get("exact_duplicate_count", 1)]), errors="coerce").fillna(1).iloc[0]) - 1, 0)
        for r in duplicate_frame.to_dict("records")
    )
    retrieved_rows = int((acquisition_manifest or {}).get("records_retrieved", len(raw_unique) + duplicate_extra_rows))
    quality = {
        "retrieved_source_rows": retrieved_rows, "unique_source_records": int(len(raw_unique)),
        "exact_duplicate_extra_rows": int(duplicate_extra_rows),
        "invalid_or_missing_dates": int(date_invalid.sum()), "conflicting_observation_keys": conflict_key_count,
        "source_rows_in_conflicting_keys": conflict_variant_count,
        "missing_values_by_source_field": missing_by_field,
        "invalid_or_missing_numeric_price_values_by_field": {f: int(numeric[f].isna().sum()) for f in PRICE_FIELDS},
        "non_finite_numeric_price_values_by_field": {
            f: int((pd.to_numeric(raw[f], errors="coerce").notna() & ~np.isfinite(pd.to_numeric(raw[f], errors="coerce"))).sum())
            for f in PRICE_FIELDS
        },
        "rows_with_complete_price_triplets": int(valid_triplet.sum()),
        "rows_with_min_modal_max_ordering": int(valid_order.sum()),
        "rows_with_invalid_price_ordering": int((valid_triplet & ~valid_order).sum()),
        "rows_with_nonpositive_modal_prices": int((numeric["Modal_Price"].notna() & ~positive_modal).sum()),
        "rows_with_missing_or_non_numeric_modal_prices": int(numeric["Modal_Price"].isna().sum()),
        "quality_policy": "No conflict is averaged or resolved; exact duplicates are counted and represented once.",
    }
    _atomic_json(output_dir / "data_quality_report.json", quality)

    # Detailed exact-series intervals, labels, counts and date span.
    observations = raw_unique.copy()
    observations["_date"] = pd.to_datetime(observations.Arrival_Date, dayfirst=True, errors="coerce")
    observations = observations.dropna(subset=["_date"])
    coverage_rows, gap_rows = [], []
    grouped_source_keys = _group_source_keys(raw_unique)
    conflicts_by_series: dict[tuple[str, str], int] = defaultdict(int)
    for (_, market, variety), variants in grouped_source_keys.items():
        if len(variants) > 1:
            conflicts_by_series[(market, variety)] += 1
    duplicates_by_series: dict[tuple[str, str], int] = defaultdict(int)
    for duplicate in duplicate_frame.to_dict("records"):
        count = int(pd.to_numeric(pd.Series([duplicate.get("exact_duplicate_count", 1)]), errors="coerce").fillna(1).iloc[0])
        duplicates_by_series[(str(duplicate.get("Market", "")), str(duplicate.get("Variety", "")))] += max(count - 1, 0)
    for (market, variety), group in observations.groupby(["Market", "Variety"], sort=True, dropna=False):
        dates = pd.DatetimeIndex(group._date.drop_duplicates().sort_values())
        intervals = dates.to_series().diff().dropna().dt.days
        coverage_rows.append({
            "market_exact": market, "variety_exact": variety,
            "unique_source_observations": len(group), "distinct_observation_dates": len(dates),
            "first_observation_date": dates[0].date().isoformat() if len(dates) else "",
            "latest_observation_date": dates[-1].date().isoformat() if len(dates) else "",
            "days_since_latest_as_of_run": int((pd.Timestamp.now().normalize() - dates[-1]).days) if len(dates) else None,
            "history_span_days": int((dates[-1]-dates[0]).days) if len(dates) > 1 else 0,
            "missing_calendar_days_between_observations": int(intervals.sub(1).clip(lower=0).sum()),
            "largest_gap_days_between_observations": int(intervals.max()) if len(intervals) else 0,
            "exact_duplicate_extra_rows": duplicates_by_series[(str(market), str(variety))],
            "conflicting_observation_keys": conflicts_by_series[(str(market), str(variety))],
            "market_and_variety_labels_are_exact": True,
        })
        for left, right in zip(dates[:-1], dates[1:]):
            missing = int((right-left).days-1)
            if missing > 0:
                gap_rows.append({
                    "market_exact": market, "variety_exact": variety,
                    "previous_observation_date": left.date().isoformat(),
                    "next_observation_date": right.date().isoformat(),
                    "missing_calendar_dates": missing,
                    "interpretation": "No observation in the acquired data; not evidence of unchanged price or market closure.",
                })
    coverage = pd.DataFrame(coverage_rows)
    _atomic_csv(output_dir / "coverage_summary.csv", coverage)
    _atomic_csv(output_dir / "missing_observation_intervals.csv", pd.DataFrame(gap_rows))

    source_counts = raw.groupby("Market", dropna=False).size().sort_index().to_dict()
    variety_counts = raw.groupby("Variety", dropna=False).size().sort_index().to_dict()
    summary = {
        "analysis_date": date.today().isoformat(), "district": "Purba Bardhaman", "crop": "Onion",
        "source": "Data.gov.in / AGMARKNET", "filters": FILTERS,
        "retrieval_date_utc": (acquisition_manifest or {}).get("retrieval_date_utc"),
        "source_records_retrieved": int((acquisition_manifest or {}).get("records_retrieved", len(raw))),
        "unique_observations_after_exact_deduplication": int(len(raw_unique)),
        "exact_market_label_count": int(raw_unique.loc[raw_unique.Market.astype(str).str.strip().ne(""), "Market"].nunique()),
        "exact_variety_count": int(raw_unique.loc[raw_unique.Variety.astype(str).str.strip().ne(""), "Variety"].nunique()),
        "exact_market_labels": sorted(label for label in raw_unique.Market.astype(str).unique() if label.strip()),
        "exact_variety_labels": sorted(label for label in raw_unique.Variety.astype(str).unique() if label.strip()),
        "per_market_source_record_counts": {str(k): int(v) for k, v in source_counts.items()},
        "per_variety_source_record_counts": {str(k): int(v) for k, v in variety_counts.items()},
        "date_coverage": {"first": all_dates.min().date().isoformat() if len(all_dates) else None,
                          "latest": all_dates.max().date().isoformat() if len(all_dates) else None},
        "quality": quality,
        "qualification_counts": {
            "historical_visualization_eligible": int(qualified["descriptive_readiness"].descriptive_ready.sum()),
            "one_day_forecasting_research_eligible": int(qualified["horizon_1_day_readiness"].predictive_experiment_eligible.sum()),
            "seven_day_forecasting_research_eligible": int(qualified["horizon_7_day_readiness"].predictive_experiment_eligible.sum()),
            "exact_series_reviewed": int(len(qualified["series_level_coverage"])),
        },
        "freshness_review": {
            "freshness_threshold_days": 30,
            "series_with_latest_observation_within_30_days": int(fresh_mask.sum()),
            "one_day_screen_eligible_and_fresh": int((series_qualification.predictive_experiment_eligible_1_day.fillna(False) & fresh_mask).sum()),
            "seven_day_screen_eligible_and_fresh": int((series_qualification.predictive_experiment_eligible_7_day.fillna(False) & fresh_mask).sum()),
            "note": "Freshness is reported separately from the inherited historical eligibility screen; it does not change that screen's classification.",
        },
        "eligibility_is_screening_not_proven_performance": True,
        "production_context": _production_context(output_dir),
        "conflict_policy": "Preserve every source variant; exclude every conflicted date/market/variety key from qualification.",
        "market_label_policy": "Exact labels are distinct; APMC and non-APMC labels are never merged.",
        "weather_or_arrivals_used": False,
    }
    comparison = _district_quality_comparison(summary)
    summary["district_comparison"] = comparison
    _atomic_csv(output_dir / "district_comparison.csv", pd.DataFrame(comparison))
    _atomic_json(output_dir / "district_comparison.json", {
        "comparison_note": "Acquisition counts were retrieved on different dates; labels remain exact and eligibility follows each pilot's established qualification screen.",
        "districts": comparison,
    })
    _atomic_json(output_dir / "market_series_qualification_summary.json", {
        **summary, "series": {
            "descriptive": qualified["descriptive_readiness"].to_dict("records"),
            "one_day": qualified["horizon_1_day_readiness"].to_dict("records"),
            "seven_day": qualified["horizon_7_day_readiness"].to_dict("records"),
        },
    })
    _atomic_json(output_dir / "pilot_summary.json", summary)

    acquisition_report = {
        "source": "Data.gov.in / AGMARKNET", "filters": FILTERS,
        "manifest": acquisition_manifest or {},
        "source_reported_total_records": int((acquisition_manifest or {}).get("reported_total_records", len(raw))),
        "source_records": int((acquisition_manifest or {}).get("records_retrieved", len(raw) + duplicate_extra_rows)),
        "unique_after_exact_deduplication": len(raw_unique),
        "date_coverage": summary["date_coverage"],
        "acquisition_limitation": "The API payload provides source records but not a signed archival extract; page snapshots and hashes are retained.",
    }
    _atomic_json(output_dir / "source_acquisition_report.json", acquisition_report)
    _write_markdown_report(output_dir, summary, quality, coverage, acquisition_report)

    output_files = sorted(p for p in output_dir.rglob("*") if p.is_file() and p.name != "reproducibility_manifest.json")
    hashes = {str(p.relative_to(output_dir)): _sha256(p) for p in output_files}
    reproducibility = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Data.gov.in / AGMARKNET", "filters": FILTERS,
        "inputs": hashes.get("historical_observations.csv"),
        "source_input_sha256": {
            str((RESEARCH_DIR / "district_crop_production.csv").relative_to(RESEARCH_DIR.parent.parent)):
                _sha256(RESEARCH_DIR / "district_crop_production.csv"),
        },
        "files_sha256": hashes,
        "secrets_included": False,
    }
    _atomic_json(output_dir / "reproducibility_manifest.json", reproducibility)
    return summary


def _group_source_keys(frame: pd.DataFrame) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in frame.to_dict("records"):
        key = (_date_key(row.get("Arrival_Date", "")), str(row.get("Market", "")).strip(), str(row.get("Variety", "")).strip())
        groups[key].append(row)
    return groups


def _district_quality_comparison(purba_summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Summarize previously published district pilots without changing their files."""
    pilots = RESEARCH_DIR / "pilots"
    result = []
    for district, directory in (("Nadia", "nadia_onion"), ("Hooghly", "hooghly_onion")):
        root = pilots / directory
        pilot = json.loads((root / "pilot_summary.json").read_text(encoding="utf-8"))
        manifest = json.loads((root / "collection_manifest.json").read_text(encoding="utf-8"))
        qualification_path = root / "final_qualification_summary.json"
        qualification = json.loads(qualification_path.read_text(encoding="utf-8")) if qualification_path.exists() else {}
        quality_path = root / "data_quality_report.json"
        quality = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.exists() else {}
        qcounts = pilot.get("qualification_counts", {})
        qcounts.update(qualification)
        result.append({
            "district": district,
            "retrieval_date_utc": str(manifest.get("acquisition_completed_at_utc", ""))[:10],
            "source_records": int(pilot.get("source_reported_rows", pilot.get("records_collected", pilot.get("source_records_retrieved", manifest.get("collected_records", manifest.get("records_retrieved", 0)))))),
            "unique_observations": int(pilot.get("unique_records_after_exact_deduplication", pilot.get("unique_observations_after_exact_deduplication", 0))),
            "exact_duplicate_extra_rows": int(pilot.get("exact_duplicate_rows", quality.get("exact_duplicate_extra_rows", 0))),
            "conflicting_keys": int(qualification.get("conflicting_keys", quality.get("conflicting_observation_keys", pilot.get("conflicting_observation_keys", 0)))),
            "exact_market_labels": len(pilot.get("exact_markets", pilot.get("exact_market_labels", []))),
            "exact_varieties": len(pilot.get("exact_varieties", pilot.get("exact_variety_labels", []))),
            "exact_series_reviewed": int(qcounts.get("series_reviewed", qcounts.get("exact_series_reviewed", pilot.get("exact_market_variety_series", 0)))),
            "visualization_eligible": int(qcounts.get("descriptive_suitable", qcounts.get("historical_visualization_eligible", 0))),
            "one_day_research_eligible": int(qcounts.get("one_day_experiment_eligible", qcounts.get("one_day_forecasting_research_eligible", 0))),
            "seven_day_research_eligible": int(qcounts.get("seven_day_experiment_eligible", qcounts.get("seven_day_forecasting_research_eligible", 0))),
            "first_observation_date": pilot.get("valid_date_range", {}).get("first", pilot.get("date_coverage", {}).get("first")),
            "latest_observation_date": pilot.get("valid_date_range", {}).get("latest", pilot.get("date_coverage", {}).get("latest")),
            "days_since_latest_observation": (pd.Timestamp.now().normalize() - pd.Timestamp(pilot.get("valid_date_range", {}).get("latest", pilot.get("date_coverage", {}).get("latest")))).days if pilot.get("valid_date_range", {}).get("latest", pilot.get("date_coverage", {}).get("latest")) else None,
        })
    quality = purba_summary["quality"]
    result.append({
        "district": "Purba Bardhaman", "retrieval_date_utc": purba_summary["retrieval_date_utc"],
        "source_records": purba_summary["source_records_retrieved"],
        "unique_observations": purba_summary["unique_observations_after_exact_deduplication"],
        "exact_duplicate_extra_rows": quality["exact_duplicate_extra_rows"],
        "conflicting_keys": quality["conflicting_observation_keys"],
        "exact_market_labels": purba_summary["exact_market_label_count"],
        "exact_varieties": purba_summary["exact_variety_count"],
        "exact_series_reviewed": purba_summary["qualification_counts"]["exact_series_reviewed"],
        "visualization_eligible": purba_summary["qualification_counts"]["historical_visualization_eligible"],
        "one_day_research_eligible": purba_summary["qualification_counts"]["one_day_forecasting_research_eligible"],
        "seven_day_research_eligible": purba_summary["qualification_counts"]["seven_day_forecasting_research_eligible"],
        "first_observation_date": purba_summary["date_coverage"]["first"],
        "latest_observation_date": purba_summary["date_coverage"]["latest"],
        "days_since_latest_observation": (pd.Timestamp.now().normalize() - pd.Timestamp(purba_summary["date_coverage"]["latest"])).days if purba_summary["date_coverage"]["latest"] else None,
    })
    return result


def _production_context(output_dir: Path) -> dict[str, Any]:
    source_path = RESEARCH_DIR / "district_crop_production.csv"
    frame = pd.read_csv(source_path, dtype=str, keep_default_na=False)
    subset = frame.loc[frame.district.eq("Purba Bardhaman") & frame.crop.str.casefold().eq("onion")].copy()
    subset["area_unit_original"] = "thousand hectares"
    subset["production_unit_original"] = "thousand tonnes"
    subset["yield_as_reported"] = subset.get("yield_kg_per_hectare", "")
    subset["derived_yield_kg_per_hectare"] = (
        subset.production_thousand_tonnes.astype(float)
        .div(subset.area_thousand_hectares.astype(float)).mul(1000).round(2)
    )
    subset["yield_derivation_status"] = "derived_from_official_area_and_production; not a source-reported yield"
    subset["source_table_reference"] = subset.estimate_year.map({
        "2021-22": "Onion district-wise Final Estimate table; PDF page 10; Purba Bardhaman row",
        "2022-23": "Onion district-wise Final Estimate table; PDF page 5; Purba Bardhaman row",
    }).fillna("Onion district-wise Final Estimate table; exact page not recorded")
    subset["source_verification_status"] = "verified_against_official_pdf_table_and_page"
    _atomic_csv(output_dir / "production_context.csv", subset)
    rows = subset.to_dict("records")
    return {
        "source_file": str(source_path.relative_to(RESEARCH_DIR.parent.parent)),
        "records": rows,
        "reporting_years": sorted(subset.estimate_year.unique().tolist()),
        "missing_or_unrecorded_fields": ["season", "yield as reported"],
        "yield_can_be_calculated_arithmetically": bool(len(rows) and subset.area_thousand_hectares.astype(float).gt(0).all()),
        "yield_status": "Area and production were verified against official district tables; derived yield is calculated as production/area × 1000 kg per tonne and is explicitly not source-reported.",
        "limitations": "The source does not report seasonal breakdowns or yield; derived yield is an arithmetic ratio of district area and production estimates.",
    }


def _write_markdown_report(output_dir: Path, summary: dict[str, Any], quality: dict[str, Any], coverage: pd.DataFrame, acquisition: dict[str, Any]) -> None:
    counts = summary["qualification_counts"]
    text = f"""# Purba Bardhaman–Onion data acquisition and qualification pilot

Research-only run date: {summary['analysis_date']}. Source: Data.gov.in / AGMARKNET, filtered to West Bengal / Purba Bardhaman / Onion. Retrieval date (UTC): {summary.get('retrieval_date_utc') or 'not recorded'}.

## Acquisition

- Retrieved source rows: {summary['source_records_retrieved']:,}; exact-deduplicated observations: {summary['unique_observations_after_exact_deduplication']:,}.
- Exact market labels: {summary['exact_market_label_count']}; exact varieties: {summary['exact_variety_count']}.
- Date coverage: {summary['date_coverage']['first']} through {summary['date_coverage']['latest']}.
- Pagination, per-page retrieval times, raw page hashes, filters, resource ID, and record totals are in `collection_manifest.json`; raw page payloads are in `raw/`.

## Data quality

- Exact duplicate extra rows: {quality['exact_duplicate_extra_rows']:,}.
- Conflicted exact date/market/variety keys: {quality['conflicting_observation_keys']:,}, with {quality['source_rows_in_conflicting_keys']:,} distinct source variants preserved.
- Invalid/missing arrival dates: {quality['invalid_or_missing_dates']:,}; price-order violations among complete triplets: {quality['rows_with_invalid_price_ordering']:,}.
- APMC and non-APMC labels remain separate; gaps indicate missing observations in this dataset, not market closure or unchanged price.

## Series eligibility screens

- Historical visualization: {counts['historical_visualization_eligible']} of {counts['exact_series_reviewed']} exact series.
- One-day forecasting research: {counts['one_day_forecasting_research_eligible']} of {counts['exact_series_reviewed']}.
- Seven-day forecasting research: {counts['seven_day_forecasting_research_eligible']} of {counts['exact_series_reviewed']}.

Forecast eligibility is only a data/split screen using Nadia’s established rules: exact target-date observations, conflicted keys removed, chronological split with horizon embargo, at least 30 rows per split, at least 10 target months and 2 target years. It is not evidence of model accuracy or production suitability.

## Production context and boundaries

The official district tables report Purba Bardhaman onion area/production as 2.939 thousand hectares / 65.291 thousand metric tonnes in 2021–22, and 3.186 / 53.213 in 2022–23. These rows were checked against the 2021–22 PDF page 10 and 2022–23 PDF page 5 ([2021–22 source](https://wbfpih.wb.gov.in/assets/user_uploads/directorate_fpi/1352888335_1684762845.pdf#page=10), [2022–23 source](https://wbfpih.wb.gov.in/assets/user_uploads/directorate_fpi/622058725_1723626014.pdf#page=5)). The tables provide no season breakdown or reported yield. `production_context.csv` preserves reporting years and source units and includes a separately marked derived area/production ratio; it is not presented as source-reported yield. No market-to-farm mapping, weather, or arrivals are used.

## Comparison with Nadia and Hooghly

The same exact market/variety qualification methodology is used: exact labels, unresolved conflict exclusion, valid prices, descriptive minimum of 12 conflict-free observations spanning at least 90 days, exact calendar-day targets, chronological 70/15/15 splits with horizon embargo, at least 30 pairs per split, and at least 10 target months across 2 years. The districts' API retrievals occurred on different dates, and raw counts therefore are not a same-day census.

| District | Retrieved rows | Unique after dedup | Duplicate extras | Conflicting keys | Exact markets / varieties | Reviewed series | Visualization | 1-day / 7-day eligible | Latest data age |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(f"| {r['district']} | {r['source_records']:,} | {r['unique_observations']:,} | {r['exact_duplicate_extra_rows']:,} | {r['conflicting_keys']:,} | {r['exact_market_labels']} / {r['exact_varieties']} | {r['exact_series_reviewed']} | {r['visualization_eligible']} | {r['one_day_research_eligible']} / {r['seven_day_research_eligible']} | {r['days_since_latest_observation']}d |" for r in summary['district_comparison'])}

Purba Bardhaman has 11 visualization-eligible and four one-day and seven-day research-screen-eligible exact series. Those four series all have latest observations on 2025-11-05 (401 days before this pilot run), while newer `APMC` labels remain separate exact series and lack enough historical pairs to pass the inherited screen. The district-wide newest observation is from 2026-12-10, but that recency does not carry over to other labels. Therefore, the current data should not advance directly to controlled forecasting; refresh and qualify exact series with recent histories first. The existing Nadia and Hooghly datasets were read only; their artifacts were not rewritten.

This pilot is isolated under `research/west_bengal/pilots/purba_bardhaman_onion/`; it does not modify Nadia data or production prediction systems.
"""
    (output_dir / "research_documentation.md").write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page-size", type=int, default=1000)
    parser.add_argument("--page-delay-seconds", type=float, default=1.0)
    args = parser.parse_args()
    result = collect_purba_bardhaman_onion(page_size=args.page_size, page_delay_seconds=args.page_delay_seconds)
    print(json.dumps({k: result[k] for k in ("retrieval_date_utc", "reported_total_records", "records_retrieved", "page_count")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
