"""Build local-first production, mandi, weather and readiness coverage reports."""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESEARCH_DIR = PROJECT_ROOT / "research" / "west_bengal"
GEOGRAPHY_PATH = RESEARCH_DIR / "geography.json"
PRODUCTION_PATH = RESEARCH_DIR / "district_crop_production.csv"
PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
RAW_DIR = PROJECT_ROOT / "datasets" / "raw"
WEATHER_PATH = PROJECT_ROOT / "datasets" / "weather" / "processed" / "weather_observations.csv"
MARKET_SOURCE_INDEX = RESEARCH_DIR / "source_snapshots" / "mandi" / "candidate_market_query_index.json"
OUTPUT_DIR = RESEARCH_DIR / "reports"
CROPS = ("potato", "tomato", "onion")
PRICE_REQUIRED = {"Arrival_Date", "Commodity", "Market", "Variety", "Min_Price", "Modal_Price", "Max_Price"}


class GeographyAuditError(ValueError):
    """Raised when source data violates an invariant needed for a trustworthy report."""


def _read_csv(path: Path, *, required: set[str] | None = None) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise GeographyAuditError(f"Could not read {path}: {exc}") from exc
    missing = sorted((required or set()) - set(frame.columns))
    if missing:
        raise GeographyAuditError(f"{path} is missing columns: {', '.join(missing)}.")
    return frame


def _candidate_pairs(geography: dict[str, Any]) -> list[tuple[str, str]]:
    pairs = [
        (str(district["name"]), str(crop).casefold())
        for district in geography.get("districts", [])
        for crop in district.get("candidate_crops", [])
    ]
    if not pairs or len(set(pairs)) != len(pairs):
        raise GeographyAuditError("Geography catalog must contain unique district/crop candidates.")
    return pairs


def _market_district_evidence(raw_dir: Path) -> dict[tuple[str, str], set[tuple[str, str]]]:
    evidence: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for path in sorted(Path(raw_dir).glob("mandi_prices_*.csv")):
        try:
            frame = pd.read_csv(path, encoding="utf-8-sig")
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
            continue
        required = {"Commodity", "Market", "District", "State"}
        if not required.issubset(frame.columns):
            continue
        for row in frame[["Commodity", "Market", "District", "State"]].dropna().itertuples(index=False):
            crop, market, district, state = (str(value).strip() for value in row)
            if crop and market and district and state:
                evidence.setdefault((crop.casefold(), market), set()).add((district, state))
    return evidence


def _load_price_series(processed_dir: Path) -> tuple[pd.DataFrame, dict[tuple[str, str], set[tuple[str, str]]]]:
    frames: list[pd.DataFrame] = []
    for crop in CROPS:
        path = Path(processed_dir) / f"mandi_prices_{crop}_cleaned.csv"
        if not path.is_file():
            continue
        frame = _read_csv(path, required=PRICE_REQUIRED)
        frame["_crop"] = crop
        frame["Arrival_Date"] = pd.to_datetime(frame["Arrival_Date"], errors="coerce")
        for column in ("Min_Price", "Modal_Price", "Max_Price"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        invalid = frame.dropna(subset=["Arrival_Date", "Market", "Variety", "Min_Price", "Modal_Price", "Max_Price"])
        if invalid.duplicated(["_crop", "Market", "Variety", "Arrival_Date"]).any():
            raise GeographyAuditError(f"{path} has duplicate crop/market/variety/date keys.")
        bad_order = invalid[~(
            invalid["Min_Price"].le(invalid["Modal_Price"])
            & invalid["Modal_Price"].le(invalid["Max_Price"])
        )]
        if not bad_order.empty:
            raise GeographyAuditError(f"{path} contains price rows where min <= modal <= max is false.")
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=[*PRICE_REQUIRED, "_crop"]), {}
    return pd.concat(frames, ignore_index=True), {}


def _series_reports(
    prices: pd.DataFrame,
    raw_evidence: dict[tuple[str, str], set[tuple[str, str]]],
    as_of: date,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    market_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    for (crop, market, variety), group in prices.groupby(["_crop", "Market", "Variety"], sort=True, dropna=False):
        data = group.dropna(subset=["Arrival_Date", "Min_Price", "Modal_Price", "Max_Price"]).sort_values("Arrival_Date")
        if data.empty:
            continue
        first = data["Arrival_Date"].min().date()
        latest = data["Arrival_Date"].max().date()
        span_days = (latest - first).days + 1
        calendar_weeks = max(1, int(pd.period_range(first, latest, freq="W-SUN").nunique()))
        observed_weeks = int(data["Arrival_Date"].dt.to_period("W-SUN").nunique())
        evidence = raw_evidence.get((str(crop).casefold(), str(market)), set())
        district_values = sorted({entry[0] for entry in evidence})
        state_values = sorted({entry[1] for entry in evidence})
        mapping_status = "source_label_single_district" if len(evidence) == 1 else (
            "ambiguous_source_district" if len(evidence) > 1 else "district_unavailable_in_raw_exports"
        )
        days_since = (as_of - latest).days
        common = {
            "state": state_values[0] if len(state_values) == 1 else "",
            "district": district_values[0] if len(district_values) == 1 else "",
            "district_mapping_status": mapping_status,
            "crop": str(crop).casefold(),
            "market": str(market),
            "variety": str(variety),
            "market_observation_count": len(data),
            "first_observation_date": first.isoformat(),
            "latest_observation_date": latest.isoformat(),
            "days_since_latest_observation": days_since,
            "history_span_calendar_days": span_days,
            "observed_calendar_weeks": observed_weeks,
            "calendar_weeks_in_span": calendar_weeks,
            "observed_week_coverage_ratio": round(observed_weeks / calendar_weeks, 4),
            "history_long_enough_to_assess": span_days >= 365,
            "observed_min_price_low": float(data["Min_Price"].min()),
            "observed_max_price_high": float(data["Max_Price"].max()),
            "observed_modal_price_low": float(data["Modal_Price"].min()),
            "observed_modal_price_high": float(data["Modal_Price"].max()),
            "market_arrivals_available": any(
                column.casefold() in {"arrival", "arrivals", "arrival_quantity", "arrivals_tonnes"}
                for column in data.columns
            ),
            "source_market_label_exact": True,
            "price_value_order_checks_passed": True,
            "history_continuity_verified": False,
            "history_quality_status": (
                "too_short_to_verify_continuity" if span_days < 365
                else "freshness_stale" if days_since > 30
                else "requires_manual_source_and_continuity_review"
            ),
        }
        market_rows.append(common)
        history_rows.append({
            "state": common["state"],
            "district": common["district"],
            "district_mapping_status": mapping_status,
            "crop": common["crop"],
            "market": common["market"],
            "variety": common["variety"],
            "first_observation_date": common["first_observation_date"],
            "latest_observation_date": common["latest_observation_date"],
            "market_observation_count": common["market_observation_count"],
            "history_span_calendar_days": span_days,
            "observed_calendar_weeks": observed_weeks,
            "calendar_weeks_in_span": calendar_weeks,
            "observed_week_coverage_ratio": common["observed_week_coverage_ratio"],
            "min_price_low": common["observed_min_price_low"],
            "max_price_high": common["observed_max_price_high"],
            "modal_price_low": common["observed_modal_price_low"],
            "modal_price_high": common["observed_modal_price_high"],
            "market_arrivals_available": common["market_arrivals_available"],
            "history_long_enough_to_assess": span_days >= 365,
            "continuous_history_verified": False,
        })
    return pd.DataFrame(market_rows), pd.DataFrame(history_rows)


def _read_market_source_snapshot(path: Path) -> pd.DataFrame:
    if not Path(path).is_file():
        return pd.DataFrame()
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise GeographyAuditError(f"Could not read Data.gov.in source snapshot index: {exc}") from exc
    rows = payload.get("snapshots") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise GeographyAuditError("Data.gov.in source snapshot index must contain a snapshots list.")
    return pd.DataFrame(rows)


def _read_sampled_market_series(index_path: Path) -> pd.DataFrame:
    """Summarize exact market/variety labels only within each stored 100-row tail sample."""
    index_path = Path(index_path)
    if not index_path.is_file():
        return pd.DataFrame()
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise GeographyAuditError(f"Could not read market sample index: {exc}") from exc
    summaries: list[dict[str, Any]] = []
    for descriptor in index.get("snapshots", []):
        if descriptor.get("query_status") != "records_found" or not descriptor.get("snapshot_file"):
            continue
        filename = Path(str(descriptor["snapshot_file"]))
        if filename.name != str(descriptor["snapshot_file"]):
            raise GeographyAuditError("Market snapshot index contains an unsafe filename.")
        try:
            payload = json.loads((index_path.parent / filename).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise GeographyAuditError(f"Could not read market source sample {filename.name}.") from exc
        records = payload.get("latest_sample_records", [])
        if not isinstance(records, list):
            raise GeographyAuditError(f"Market source sample {filename.name} has invalid records.")
        frame = pd.DataFrame(records)
        if frame.empty or not {"Market", "Variety", "Arrival_Date"}.issubset(frame.columns):
            continue
        frame["Arrival_Date"] = pd.to_datetime(frame["Arrival_Date"], errors="coerce", dayfirst=True)
        for col in ("Min_Price", "Modal_Price", "Max_Price"):
            if col in frame:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
        for (market, variety), group in frame.groupby(["Market", "Variety"], dropna=False, sort=True):
            group = group.dropna(subset=["Arrival_Date"])
            if group.empty:
                continue
            min_values = group["Min_Price"].dropna() if "Min_Price" in group else pd.Series(dtype=float)
            max_values = group["Max_Price"].dropna() if "Max_Price" in group else pd.Series(dtype=float)
            modal_values = group["Modal_Price"].dropna() if "Modal_Price" in group else pd.Series(dtype=float)
            valid_order = (
                {"Min_Price", "Modal_Price", "Max_Price"}.issubset(group.columns)
                and group[["Min_Price", "Modal_Price", "Max_Price"]].notna().all(axis=None)
                and group["Min_Price"].le(group["Modal_Price"]).all()
                and group["Modal_Price"].le(group["Max_Price"]).all()
            )
            summaries.append({
                "state": descriptor.get("state", "West Bengal"),
                "district": descriptor.get("district", ""),
                "crop": str(descriptor.get("crop", "")).casefold(),
                "market": str(market),
                "variety": str(variety),
                "source_market_label_exact": True,
                "source_total_rows_across_district_crop": descriptor.get("source_total_rows_for_filter"),
                "sampled_market_variety_observations": len(group),
                "sample_first_observation_date": group["Arrival_Date"].min().date().isoformat(),
                "sample_latest_observation_date": group["Arrival_Date"].max().date().isoformat(),
                "sample_min_price_low": float(min_values.min()) if not min_values.empty else None,
                "sample_max_price_high": float(max_values.max()) if not max_values.empty else None,
                "sample_modal_price_low": float(modal_values.min()) if not modal_values.empty else None,
                "sample_modal_price_high": float(modal_values.max()) if not modal_values.empty else None,
                "price_value_order_checks_passed_in_sample": bool(valid_order),
                "full_series_continuity_verified": False,
                "source_snapshot_file": filename.name,
            })
    return pd.DataFrame(summaries)


def build_geography_assessment(
    *,
    as_of_date: date | None = None,
    geography_path: Path = GEOGRAPHY_PATH,
    production_path: Path = PRODUCTION_PATH,
    processed_dir: Path = PROCESSED_DIR,
    raw_dir: Path = RAW_DIR,
    weather_path: Path = WEATHER_PATH,
    market_source_index_path: Path = MARKET_SOURCE_INDEX,
) -> dict[str, pd.DataFrame]:
    """Build the six reproducible coverage reports without modifying source data."""
    as_of = as_of_date or date.today()
    try:
        geography = json.loads(Path(geography_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise GeographyAuditError(f"Could not load geography catalog: {exc}") from exc
    if geography.get("state", {}).get("name") != "West Bengal":
        raise GeographyAuditError("This audit currently requires a West Bengal geography catalog.")
    candidates = _candidate_pairs(geography)
    production = _read_csv(
        Path(production_path),
        required={"district", "crop", "estimate_year", "area_thousand_hectares", "production_thousand_tonnes"},
    )
    production["crop"] = production["crop"].astype("string").str.casefold()
    production["district"] = production["district"].astype("string").str.strip()
    local_production = {
        (str(row.district), str(row.crop)): row
        for row in production.itertuples(index=False)
    }
    prices, _ = _load_price_series(Path(processed_dir))
    market_report, history_report = _series_reports(prices, _market_district_evidence(Path(raw_dir)), as_of)
    source_market_report = _read_market_source_snapshot(Path(market_source_index_path))
    sampled_market_series = _read_sampled_market_series(Path(market_source_index_path))
    if weather_path.is_file():
        weather = _read_csv(Path(weather_path), required={"location_id", "district", "observation_date"})
    else:
        weather = pd.DataFrame(columns=["location_id", "district", "observation_date"])

    production_rows: list[dict[str, Any]] = []
    readiness_rows: list[dict[str, Any]] = []
    weather_rows: list[dict[str, Any]] = []
    for district, crop in candidates:
        production_record = local_production.get((district, crop))
        production_history = production.loc[
            production["district"].astype("string").eq(district)
            & production["crop"].astype("string").eq(crop)
        ] if not production.empty else pd.DataFrame()
        production_quality = (
            "review_required" if not production_history.empty and production_history["transcription_status"].astype("string").str.contains(
                "verification_needed|crosswalk", case=False, regex=True, na=False,
            ).any() else
            "transcribed_source_values" if production_record is not None else
            "not_assessed"
        )
        district_prices = market_report.loc[
            market_report.get("district", pd.Series(dtype=str)).astype("string").eq(district)
            & market_report.get("crop", pd.Series(dtype=str)).astype("string").eq(crop)
        ] if not market_report.empty else pd.DataFrame()
        price_count = int(district_prices["market_observation_count"].sum()) if not district_prices.empty else 0
        latest_price = (
            district_prices["latest_observation_date"].max() if not district_prices.empty else ""
        )
        exact_weather = weather.loc[
            weather["district"].astype("string").str.casefold().eq(district.casefold())
        ] if not weather.empty else pd.DataFrame()
        source_match = source_market_report.loc[
            source_market_report.get("district", pd.Series(dtype=str)).astype("string").eq(district)
            & source_market_report.get("crop", pd.Series(dtype=str)).astype("string").eq(crop)
        ] if not source_market_report.empty else pd.DataFrame()
        source_candidate = source_match.iloc[0] if not source_match.empty else None
        source_rows = (
            getattr(source_candidate, "source_total_rows_for_filter", None)
            if source_candidate is not None else None
        )
        source_status = (
            "local_district_values_obtained" if production_record is not None else
            "district_dataset_identified_values_not_ingested" if crop == "potato" else
            "no_district_values_obtained"
        )
        production_rows.append({
            "state": "West Bengal",
            "district": district,
            "crop": crop,
            "district_level_source_identified": crop in {"potato", "tomato", "onion"},
            "local_production_values_available": production_record is not None,
            "estimate_year": getattr(production_record, "estimate_year", "") if production_record is not None else "",
            "available_estimate_years": ";".join(sorted(production_history["estimate_year"].astype(str).unique())) if not production_history.empty else "",
            "estimate_type": getattr(production_record, "estimate_type", "") if production_record is not None else "",
            "area_thousand_hectares": getattr(production_record, "area_thousand_hectares", "") if production_record is not None else "",
            "production_thousand_tonnes": getattr(production_record, "production_thousand_tonnes", "") if production_record is not None else "",
            "yield_kg_per_hectare": getattr(production_record, "yield_kg_per_hectare", "") if production_record is not None else "",
            "season": getattr(production_record, "season", "") if production_record is not None else "",
            "data_status": source_status,
            "production_data_quality_status": production_quality,
            "source_id": getattr(production_record, "source_id", "") if production_record is not None else (
                "des_district_apy_upag" if crop == "potato" else "wb_fpi_horticulture_2022_23"
            ),
        })
        weather_rows.append({
            "state": "West Bengal",
            "district": district,
            "crop": crop,
            "weather_location_count": int(exact_weather["location_id"].nunique()) if not exact_weather.empty else 0,
            "weather_observation_count": len(exact_weather),
            "weather_locations": ";".join(sorted(exact_weather["location_id"].dropna().astype(str).unique())) if not exact_weather.empty else "",
            "weather_location_mapping_status": "exact_district_label_only; verify agricultural relevance" if not exact_weather.empty else "no_district_weather_location_mapped",
        })
        readiness_rows.append({
            "assessment_date": as_of.isoformat(),
            "state": "West Bengal",
            "district": district,
            "crop": crop,
            "research_candidate": True,
            "production_data_available_locally": production_record is not None,
            "production_data_quality_status": production_quality,
            "market_price_data_available": price_count > 0,
            "upstream_market_price_data_available": bool(source_rows and int(source_rows) > 0),
            "upstream_source_record_count": source_rows,
            "upstream_latest_observation_date_in_sample": getattr(source_candidate, "latest_available_date_in_sample", "") if source_candidate is not None else "",
            "upstream_market_labels_in_latest_sample": getattr(source_candidate, "exact_market_labels_in_latest_sample", "") if source_candidate is not None else "",
            "market_series_count": len(district_prices),
            "market_observation_count": price_count,
            "latest_market_observation_date": latest_price,
            "market_history_quality_verified": bool(
                not district_prices.empty and district_prices["history_continuity_verified"].all()
            ),
            "data_quality_verified": bool(
                production_quality == "independently_verified"
                and not district_prices.empty
                and district_prices["history_continuity_verified"].all()
            ),
            "weather_location_available": not exact_weather.empty,
            "market_to_production_region_mapping_verified": False,
            "potentially_suitable_for_experimentation": False,
            "eligible_for_forecasting": False,
            "readiness_status": "research_candidate_data_gaps",
            "readiness_reason": (
                f"OGD snapshot reports {int(source_rows):,} source rows, but they are not part of the local "
                "processed training data; full series continuity and agricultural weather mapping still need "
                "review. No forecast eligibility is implied."
                if source_rows is not None and int(source_rows) > 0 else
                "The OGD query returned no records for this district/crop at snapshot time; this is not a "
                "claim about production suitability. No forecast eligibility is implied."
                if source_candidate is not None and source_rows == 0 else
                "No local price series or upstream snapshot is available for this candidate district/crop. "
                "No forecast eligibility is implied."
            ),
        })

    # Preserve city-point provenance as an independent record, not as a surrogate for candidate districts.
    for location_id, group in weather.groupby("location_id", dropna=False, sort=True) if not weather.empty else []:
        weather_rows.append({
            "state": str(group["state"].iloc[0]) if "state" in group and len(group) else "West Bengal",
            "district": str(group["district"].iloc[0]) if "district" in group and len(group) else "",
            "crop": "",
            "weather_location_count": 1,
            "weather_observation_count": len(group),
            "weather_locations": str(location_id),
            "weather_location_mapping_status": "existing_observation_location; not linked to production region or wholesale market",
        })
    return {
        "district_crop_production_availability": pd.DataFrame(production_rows),
        "district_market_coverage": market_report,
        "district_market_source_coverage": source_market_report,
        "district_market_sampled_series_coverage": sampled_market_series,
        "price_history_availability": history_report,
        "weather_location_coverage": pd.DataFrame(weather_rows),
        "district_readiness": pd.DataFrame(readiness_rows),
    }


def write_geography_assessment(
    reports: dict[str, pd.DataFrame], output_dir: Path = OUTPUT_DIR,
) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for name, frame in reports.items():
        path = output_dir / f"{name}.csv"
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        outputs.append(path)
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of-date", type=date.fromisoformat, default=None)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    reports = build_geography_assessment(as_of_date=args.as_of_date)
    outputs = write_geography_assessment(reports, args.output_dir)
    for path in outputs:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
