"""Qualification-only audit and immutable bundle publisher for Nadia onion arrivals."""
from __future__ import annotations

from datetime import datetime, timezone
from calendar import monthrange
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.agriculture.district_market_pilot import PILOT_DIR

PILOT = PILOT_DIR
SUPPLY = PILOT / "supply_arrivals"
SCHEMA_VERSION = "nadia-arrivals-v1.2"
NORMALIZED_COLUMNS = [
    "observation_date", "state", "district", "market_exact", "market_id", "commodity",
    "arrival_quantity", "arrival_unit", "unit_status", "source", "publication_timestamp_utc",
    "publication_timestamp_status", "collected_at_utc", "source_snapshot", "source_record",
    "quality_status", "arrival_feature_eligible",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_research_schema(arrivals: pd.DataFrame, *, pilot_dir: Path = PILOT) -> pd.DataFrame:
    """Map preserved CEDA rows into explicit daily-grain research schema.

    Unit and publication timestamp remain unknown: neither is present on the
    source record. Collection time is retained as acquisition provenance only.
    """
    required = {"observation_date", "state", "district", "market_exact", "market_id", "crop",
                "arrival_quantity", "arrival_unit", "unit_status", "source", "source_record",
                "collected_at_utc", "quality_status"}
    missing = sorted(required - set(arrivals.columns))
    if missing:
        raise ValueError(f"Arrival source missing columns: {', '.join(missing)}")
    frame = arrivals.copy()
    dates = pd.to_datetime(frame.observation_date, errors="coerce")
    quantities = pd.to_numeric(frame.arrival_quantity, errors="coerce")
    frame["observation_date"] = dates.dt.strftime("%Y-%m-%d").fillna("")
    source_snapshots = []
    for value in frame.observation_date:
        parsed = pd.to_datetime(value, errors="coerce")
        if pd.isna(parsed):
            source_snapshots.append("")
            continue
        month_start = parsed.to_period("M").start_time.date().isoformat()
        month_end = parsed.date().replace(day=monthrange(parsed.year, parsed.month)[1])
        source_snapshots.append(f"raw/pages/{month_start}_{month_end.isoformat()}.json")
    frame["source_snapshot"] = source_snapshots
    frame["commodity"] = frame.pop("crop").astype(str)
    frame["arrival_quantity"] = quantities
    # Preserve a source-provided unit if one ever exists; never populate from convention.
    frame["arrival_unit"] = frame.arrival_unit.where(frame.arrival_unit.notna(), None)
    frame["publication_timestamp_utc"] = None
    frame["publication_timestamp_status"] = "not_returned_by_CEDA_quantity_response"
    frame["arrival_feature_eligible"] = False
    frame = frame.rename(columns={"market_exact": "market_exact", "collected_at_utc": "collected_at_utc"})
    frame = frame.reindex(columns=NORMALIZED_COLUMNS)
    validate_normalized_schema(frame)
    return frame


def validate_normalized_schema(frame: pd.DataFrame) -> None:
    missing = sorted(set(NORMALIZED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Normalized arrival schema missing columns: {', '.join(missing)}")
    if frame.market_exact.fillna("").astype(str).str.strip().eq("").any():
        raise ValueError("Market labels must be preserved and non-empty")
    if frame.commodity.fillna("").astype(str).str.strip().eq("").any():
        raise ValueError("Commodity labels must be preserved and non-empty")
    parsed_dates = pd.to_datetime(frame.observation_date, errors="coerce")
    if parsed_dates.isna().any():
        raise ValueError("Every normalized record must have a parseable observation date")
    quantities = pd.to_numeric(frame.arrival_quantity, errors="coerce")
    invalid = quantities.isna() | quantities.lt(0)
    declared_invalid = frame.quality_status.astype(str).eq("invalid_or_missing_quantity")
    if (invalid & ~declared_invalid).any():
        raise ValueError("Missing or negative quantities must carry invalid_or_missing_quantity status")
    publication_values = frame.publication_timestamp_utc.replace("", pd.NA)
    if publication_values.notna().any() and pd.to_datetime(publication_values, utc=True, errors="coerce").isna().any():
        raise ValueError("Publication timestamps must be valid UTC timestamps or null")
    # No record is feature eligible unless external qualification explicitly changes the policy.
    eligible_values = frame.arrival_feature_eligible.fillna(False).astype(str).str.casefold().isin({"true", "1", "yes"})
    if eligible_values.any():
        raise ValueError("Current source cannot establish unit, variety, and issue-time availability")


def audit_arrival_completeness(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return market/year coverage, inter-observation gaps, and duplicate/conflict keys."""
    data = frame.copy()
    data["_date"] = pd.to_datetime(data.observation_date, errors="coerce")
    data["_quantity"] = pd.to_numeric(data.arrival_quantity, errors="coerce")
    data["_year"] = data._date.dt.year
    group_keys = ["market_exact", "commodity", "observation_date"]
    keys = data.dropna(subset=["_date"]).groupby(group_keys, dropna=False).agg(
        records=("_quantity", "size"), distinct_quantities=("_quantity", "nunique"),
        quantity_min=("_quantity", "min"), quantity_max=("_quantity", "max"),
    ).reset_index()
    duplicate_conflicts = keys.loc[keys.records.gt(1)].copy()
    duplicate_conflicts["duplicate_type"] = np.where(duplicate_conflicts.distinct_quantities.gt(1), "conflicting_quantities", "exact_duplicate_quantity")
    duplicate_conflicts = duplicate_conflicts.rename(columns={"observation_date": "observation_date"})

    coverage_rows, gap_rows = [], []
    for market, market_rows in data.dropna(subset=["_date"]).groupby("market_exact", sort=True):
        market_rows = market_rows.sort_values("_date")
        distinct_dates = pd.Series(market_rows._date.drop_duplicates().sort_values().to_list())
        date_diff = distinct_dates.diff().dt.days
        for idx in range(1, len(distinct_dates)):
            days = int(date_diff.iloc[idx])
            if days > 1:
                gap_rows.append({"market_exact": market, "previous_observation_date": distinct_dates.iloc[idx-1].date().isoformat(),
                                 "next_observation_date": distinct_dates.iloc[idx].date().isoformat(), "missing_calendar_dates": days-1,
                                 "gap_classification": "no_record_in_acquired_snapshot; not evidence of zero arrivals"})
        for year, year_rows in market_rows.groupby(market_rows._date.dt.year, sort=True):
            year_dates = pd.Series(year_rows._date.drop_duplicates().sort_values().to_list())
            year_gaps = year_dates.diff().dt.days.dropna()
            span_days = int((year_dates.iloc[-1] - year_dates.iloc[0]).days + 1)
            year_keys = duplicate_conflicts.loc[
                duplicate_conflicts.market_exact.eq(market)
                & pd.to_datetime(duplicate_conflicts.observation_date).dt.year.eq(year)
            ]
            coverage_rows.append({
                "market_exact": market, "commodity": str(year_rows.commodity.iloc[0]), "reporting_year": int(year),
                "records": int(len(year_rows)), "distinct_observation_dates": int(len(year_dates)),
                "first_observation_date": year_dates.iloc[0].date().isoformat(), "last_observation_date": year_dates.iloc[-1].date().isoformat(),
                "observed_span_days": span_days, "missing_dates_inside_observed_span": max(0, span_days-len(year_dates)),
                "gap_intervals_inside_year": int(year_gaps.gt(1).sum()), "longest_gap_days_between_records": int(year_gaps.max()) if len(year_gaps) else 0,
                "median_days_between_observations": float(year_gaps.median()) if len(year_gaps) else np.nan,
                "repeated_market_crop_date_keys": int(len(year_keys)),
                "conflicting_quantity_keys": int(year_keys.duplicate_type.eq("conflicting_quantities").sum()),
                "missing_quantity_records": int(year_rows._quantity.isna().sum()),
                "negative_quantity_records": int(year_rows._quantity.lt(0).sum()),
                "arrival_unit_status": "unknown_not_returned_by_CEDA", "observed_grain": "daily-date observation; reporting availability time unknown",
            })
    coverage = pd.DataFrame(coverage_rows)
    gaps = pd.DataFrame(gap_rows, columns=["market_exact", "previous_observation_date", "next_observation_date", "missing_calendar_dates", "gap_classification"])
    conflicts = pd.DataFrame(duplicate_conflicts, columns=["market_exact", "commodity", "observation_date", "records", "distinct_quantities", "quantity_min", "quantity_max", "duplicate_type"])
    return coverage, gaps, conflicts


def align_market_dates(arrivals: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Audit same-crop exact market/date matches without expanding to varieties."""
    price = prices.copy()
    price["_date"] = pd.to_datetime(price.Arrival_Date, dayfirst=True, errors="coerce").dt.normalize()
    price["_commodity"] = price.Commodity.astype(str).str.strip().str.casefold()
    price["_market"] = price.Market.astype(str)
    price["_natural_key"] = list(zip(price._date, price._market, price._commodity, price.Variety))
    duplicated_prices = set(
        price.dropna(subset=["_date"]).groupby(["_date", "_market", "_commodity", "Variety"], dropna=False)
        .size().loc[lambda counts: counts.gt(1)].index
    )
    for col in ("Modal_Price", "Min_Price", "Max_Price"):
        price[col] = pd.to_numeric(price[col], errors="coerce")
    valid = price.loc[
        price._date.notna() & price.Modal_Price.gt(0)
        & price.Min_Price.le(price.Modal_Price) & price.Modal_Price.le(price.Max_Price)
    ].copy()
    valid = valid.loc[~valid._natural_key.isin(duplicated_prices)]
    price_index = valid.groupby(["_date", "_market", "_commodity"], dropna=False).agg(
        valid_price_records=("Modal_Price", "size"), price_varieties=("Variety", "nunique"),
    )
    market_day_index = valid.groupby(["_date", "_market"], dropna=False).agg(
        available_commodities=("_commodity", lambda values: ";".join(sorted(set(values)))),
    )
    rows = []
    for row in arrivals.itertuples(index=False):
        day = pd.to_datetime(row.observation_date, errors="coerce")
        crop = str(row.commodity).strip().casefold()
        key = (day.normalize(), str(row.market_exact), crop) if pd.notna(day) else None
        price_match = price_index.loc[key] if key is not None and key in price_index.index else None
        quantity_status = str(row.quality_status)
        status = "matched_exact_market_date_crop_no_variety_dimension" if price_match is not None else "no_exact_market_date_crop_price_match"
        reason = "exact crop, market label, and date found" if price_match is not None else "no valid price row for exact crop, market label, and date"
        if price_match is None and key is not None:
            market_day_key = (day.normalize(), str(row.market_exact))
            if market_day_key in market_day_index.index:
                other = market_day_index.loc[market_day_key].available_commodities
                reason = f"market/date has price rows for other commodity/commodities: {other}"
        if pd.isna(day):
            status = "invalid_observation_date"
        elif quantity_status != "valid_quantity":
            status = "invalid_or_missing_arrival_quantity"
        rows.append({
            "observation_date": day.date().isoformat() if pd.notna(day) else "", "market_exact": row.market_exact,
            "commodity": row.commodity, "arrival_quantity": row.arrival_quantity, "arrival_unit": row.arrival_unit,
            "unit_status": row.unit_status, "source": row.source,
            "matching_valid_price_records": int(price_match.valid_price_records) if price_match is not None else 0,
            "matching_price_varieties": int(price_match.price_varieties) if price_match is not None else 0,
            "alignment_status": status, "alignment_reason": reason, "price_grain": "market × date × commodity × variety",
            "arrival_grain": "market × date × commodity", "period_comparability": "same calendar-date label; source publication time and time zone unavailable",
            "variety_assignment": "not_available_and_not_inferred", "arrival_feature_eligible": False,
        })
    return pd.DataFrame(rows)


def audit_event_availability(events: pd.DataFrame, arrivals: pd.DataFrame) -> pd.DataFrame:
    """Separate retrospective prior-date association from verified issue-time data."""
    data = arrivals.copy()
    data["_date"] = pd.to_datetime(data.observation_date, errors="coerce")
    data["_qty"] = pd.to_numeric(data.arrival_quantity, errors="coerce")
    rows = []
    event_rows = events.loc[events.large_movement_20pct.astype(str).str.casefold().eq("true")].copy()
    for event in event_rows.itertuples(index=False):
        issue = pd.to_datetime(event.issue_date, errors="coerce")
        known = data.loc[
            data.market_exact.astype(str).eq(str(event.market)) & data._date.lt(issue)
            & data.quality_status.eq("valid_quantity")
        ].sort_values("_date")
        last = known.iloc[-1] if len(known) else None
        rows.append({
            "issue_date": issue.date().isoformat() if pd.notna(issue) else "", "target_date": str(event.target_date),
            "market_exact": str(event.market), "variety_exact": str(event.variety), "horizon_days": int(event.horizon_days),
            "large_movement_20pct": True, "retrospective_strictly_prior_arrival_exists": last is not None,
            "latest_prior_observation_date": last["_date"].date().isoformat() if last is not None else "",
            "latest_prior_quantity_raw_unknown_unit": float(last["_qty"]) if last is not None else np.nan,
            "verified_publication_timestamp_exists": False, "usable_as_issue_time_feature": False,
            "availability_classification": "retrospective_only_publication_time_unknown" if last is not None else "no_prior_record_in_acquired_years",
            "causality_assessed": False,
        })
    return pd.DataFrame(rows)


def _json_write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def publish_qualification_bundle(*, pilot_dir: Path = PILOT, output_root: Path | None = None) -> Path:
    """Build and atomically publish an immutable, content-addressed qualification bundle."""
    root = Path(pilot_dir)
    supply = root / "supply_arrivals"
    arrivals_path = supply / "historical_market_arrivals.csv"
    prices_path = root / "historical_observations.csv"
    events_path = root / "experiments" / "error_analysis.csv"
    collection_manifest_path = supply / "collection_manifest.json"
    fingerprint = hashlib.sha256((SCHEMA_VERSION + "".join(_sha256(p) for p in (arrivals_path, prices_path, events_path, collection_manifest_path))).encode()).hexdigest()
    destination_root = Path(output_root) if output_root else supply / "qualification"
    destination_root.mkdir(parents=True, exist_ok=True)
    destination = destination_root / f"assessment_{fingerprint[:16]}"
    if destination.exists():
        manifest_path = destination / "manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text()).get("input_fingerprint") == fingerprint:
            return destination
        raise FileExistsError(f"Refusing to overwrite existing research bundle: {destination}")

    source = pd.read_csv(arrivals_path, dtype=str, keep_default_na=False)
    prices = pd.read_csv(prices_path, dtype=str, keep_default_na=False)
    events = pd.read_csv(events_path, dtype=str, keep_default_na=False)
    normalized = normalize_research_schema(source, pilot_dir=root)
    coverage, gaps, duplicates = audit_arrival_completeness(normalized)
    alignment = align_market_dates(normalized, prices)
    event_audit = audit_event_availability(events, normalized)
    valid = normalized.quality_status.eq("valid_quantity")
    market_dates = pd.to_datetime(normalized.observation_date, errors="coerce")
    exact_matches = alignment.alignment_status.eq("matched_exact_market_date_crop_no_variety_dimension")
    source_records = normalized.source_record.map(lambda value: json.loads(value) if isinstance(value, str) and value else {})
    source_fields = sorted({key for record in source_records for key in record})
    summary = {
        "assessment": "Nadia onion arrival data qualification",
        "schema_version": SCHEMA_VERSION,
        "research_only": True,
        "source_rows": int(len(normalized)),
        "valid_quantity_rows": int(valid.sum()),
        "invalid_or_missing_quantity_rows": int((~valid).sum()),
        "unit_verified_rows": int(normalized.arrival_unit.astype(str).str.strip().ne("").sum()),
        "publication_timestamp_verified_rows": int(normalized.publication_timestamp_utc.notna().sum()),
        "client_collection_timestamp_rows": int(normalized.collected_at_utc.notna().sum()),
        "source_payload_fields": source_fields,
        "source_unit_field_present": any(key in source_fields for key in ("unit", "arrival_unit", "qty_unit", "unit_name")),
        "source_publication_or_update_time_field_present": any("publish" in key.casefold() or "update" in key.casefold() or "revision" in key.casefold() for key in source_fields),
        "documented_generic_dmi_arrival_unit": "tons (AGMARKNET manual); market-local units may be converted to DMI standard, but conversion metadata is absent from these CEDA rows",
        "generic_unit_applied_to_observations": False,
        "markets": sorted(normalized.market_exact.astype(str).unique().tolist()),
        "years_with_records": sorted(map(int, market_dates.dt.year.dropna().unique().tolist())),
        "first_observation_date": str(market_dates.min().date()),
        "last_observation_date": str(market_dates.max().date()),
        "exact_market_date_crop_price_matches": int(exact_matches.sum()),
        "unmatched_arrival_rows": int((~exact_matches).sum()),
        "duplicate_market_crop_date_keys": int(len(duplicates)),
        "duplicate_excess_rows": int((duplicates.records - 1).sum()) if len(duplicates) else 0,
        "conflicting_quantity_keys": int(duplicates.duplicate_type.eq("conflicting_quantities").sum()) if len(duplicates) else 0,
        "arrival_feature_eligible": False,
        "feature_ineligibility_reasons": [
            "CEDA quantity response does not return an arrival unit or per-market conversion metadata",
            "no original publication or availability timestamp is returned",
            "arrival grain has no variety field while Phase 4.3 targets are variety-specific",
        ],
        "publication_time": "Collection timestamp records when the research client fetched the snapshot, not when AGMARKNET first published or revised the observation.",
        "date_grain": "CEDA daily quantity query returns a market/date/commodity quantity. Missing dates mean no row was returned; zero arrivals cannot be inferred.",
        "event_availability": {
            "large_movement_rows": int(len(event_audit)),
            "retrospective_prior_record_count": int(event_audit.retrospective_strictly_prior_arrival_exists.sum()),
            "verified_available_at_issue_count": int(event_audit.usable_as_issue_time_feature.sum()),
            "unverified_prior_record_count": int(event_audit.availability_classification.eq("retrospective_only_publication_time_unknown").sum()),
            "not_assessed_for_causality": True,
        },
    }
    temp_dir = Path(tempfile.mkdtemp(prefix=".qualification-", dir=destination_root))
    try:
        normalized.to_csv(temp_dir / "normalized_market_arrivals.csv", index=False)
        coverage.to_csv(temp_dir / "market_year_completeness.csv", index=False)
        gaps.to_csv(temp_dir / "market_reporting_gaps.csv", index=False)
        duplicates.to_csv(temp_dir / "duplicate_conflict_audit.csv", index=False)
        alignment.to_csv(temp_dir / "price_arrival_alignment.csv", index=False)
        alignment.loc[~alignment.alignment_status.eq("matched_exact_market_date_crop_no_variety_dimension")].to_csv(temp_dir / "unmatched_arrivals.csv", index=False)
        event_audit.to_csv(temp_dir / "large_event_availability.csv", index=False)
        # Validate the serialized dataset before it can become visible at its final path.
        roundtrip = pd.read_csv(temp_dir / "normalized_market_arrivals.csv", keep_default_na=False)
        validate_normalized_schema(roundtrip)
        if len(roundtrip) != len(normalized):
            raise ValueError("Published dataset row count changed during serialization")
        summary["source_snapshots"] = json.loads(collection_manifest_path.read_text(encoding="utf-8")).get("pages", [])
        summary["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
        _json_write(temp_dir / "qualification_summary.json", summary)
        files = {}
        for path in sorted(temp_dir.iterdir()):
            if path.is_file():
                files[path.name] = {"sha256": _sha256(path), "bytes": path.stat().st_size}
        manifest = {
            "schema_version": SCHEMA_VERSION, "input_fingerprint": fingerprint,
            "inputs": {str(path.relative_to(root)): _sha256(path) for path in (arrivals_path, prices_path, events_path, collection_manifest_path)},
            "files": files, "publication_policy": "immutable_content_addressed_atomic_directory_publish",
        }
        _json_write(temp_dir / "manifest.json", manifest)
        try:
            os.rename(temp_dir, destination)
        except FileExistsError:
            existing = destination / "manifest.json"
            if not existing.exists() or json.loads(existing.read_text()).get("input_fingerprint") != fingerprint:
                raise
            shutil.rmtree(temp_dir)
    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        raise
    return destination


def main() -> int:
    destination = publish_qualification_bundle()
    print(json.dumps({"published_bundle": str(destination)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
