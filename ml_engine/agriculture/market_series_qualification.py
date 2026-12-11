"""Reproducible research-only qualification of exact Nadia onion market series."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from ml_engine.agriculture.district_market_pilot import PILOT_DIR
from ml_engine.evaluation.apmc_split_strategy_audit import assign_series_splits

SERIES = ["Market", "Variety"]
KEY = ["Arrival_Date", *SERIES]
MIN_SPLIT_ROWS = 30
DESCRIPTIVE_MIN_ROWS = 12
DESCRIPTIVE_MIN_SPAN_DAYS = 90


def _load(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame["Arrival_Date"] = pd.to_datetime(frame["Arrival_Date"], dayfirst=True, errors="coerce").dt.normalize()
    for col in ("Min_Price", "Modal_Price", "Max_Price"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def analyze(frame: pd.DataFrame, duplicate_rows: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Calculate coverage, conflicts, duplicates, readiness and continuity without collapsing labels."""
    data = frame.copy()
    data["Arrival_Date"] = pd.to_datetime(data["Arrival_Date"], errors="coerce").dt.normalize()
    for col in ("Min_Price", "Modal_Price", "Max_Price"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["Arrival_Date"])
    conflict_keys = data.groupby(KEY, dropna=False).size()
    conflict_keys = conflict_keys[conflict_keys > 1]
    # A conflicting key is an unresolved source observation, irrespective of which fields differ.
    # Remove every variant from forecasting, never select or average a price.
    conflict_set = set(conflict_keys.index.tolist())
    data["_key"] = list(zip(data.Arrival_Date, data.Market, data.Variety))
    data["_conflict"] = data["_key"].isin(conflict_set)
    data["_valid_price"] = data.Modal_Price.gt(0) & data.Min_Price.le(data.Modal_Price) & data.Modal_Price.le(data.Max_Price)
    clean = data.loc[~data._conflict & data._valid_price].copy()

    coverage, gaps, desc, horizons = [], [], [], {1: [], 7: []}
    for (market, variety), grp in data.groupby(SERIES, sort=True, dropna=False):
        dates = pd.DatetimeIndex(grp.Arrival_Date.drop_duplicates().sort_values())
        differences = dates.to_series().diff().dropna().dt.days
        conflict_count = int(grp._conflict.sum())
        dups = 0
        if duplicate_rows is not None and not duplicate_rows.empty and {"Market", "Variety", "Arrival_Date", "exact_duplicate_count"}.issubset(duplicate_rows.columns):
            match = duplicate_rows[(duplicate_rows.Market.astype(str) == str(market)) & (duplicate_rows.Variety.astype(str) == str(variety))]
            dups = int((pd.to_numeric(match.get("exact_duplicate_count", 1), errors="coerce").fillna(1) - 1).sum()) if len(match) else 0
        missing_days = int(differences.sub(1).clip(lower=0).sum())
        for a, b in zip(dates[:-1], dates[1:]):
            delta = (b-a).days
            if delta > 1:
                gaps.append({"market_exact": market, "variety_exact": variety, "gap_start": (a + pd.Timedelta(1, unit="D")).date().isoformat(), "gap_end": (b - pd.Timedelta(1, unit="D")).date().isoformat(), "missing_calendar_days": delta-1,
                             "gap_class": "long_90d_plus" if delta-1 >= 90 else "extended_14_89d" if delta-1 >= 14 else "intermittent_3_13d" if delta-1 >= 3 else "short_1_2d",
                             "interpretation": "reporting interval only; does not establish market closure"})
        span = (dates[-1] - dates[0]).days if len(dates) else 0
        latest = dates[-1] if len(dates) else pd.NaT
        month_counts = grp.Arrival_Date.dt.month.value_counts().sort_index()
        year_counts = grp.Arrival_Date.dt.year.value_counts().sort_index()
        rec = {"market_exact": market, "variety_exact": variety, "source_unique_observations": len(grp), "distinct_observation_dates": len(dates), "first_observation_date": dates[0].date().isoformat() if len(dates) else "", "latest_observation_date": latest.date().isoformat() if len(dates) else "", "missing_calendar_days_between_first_and_latest": missing_days, "largest_gap_days_between_observations": int(differences.max()) if len(differences) else 0, "median_interval_days": float(differences.median()) if len(differences) else None, "observations_per_calendar_month_number": json.dumps({str(int(k)): int(v) for k, v in month_counts.items()}, sort_keys=True), "observations_per_year": json.dumps({str(int(k)): int(v) for k, v in year_counts.items()}, sort_keys=True), "exact_duplicate_extra_source_rows": dups, "conflicting_observation_keys": conflict_count, "invalid_price_rows": int((~grp._valid_price).sum()), "days_since_latest_as_of_run": (pd.Timestamp.now().normalize()-latest).days if len(dates) else None, "months_with_observations": grp.Arrival_Date.dt.to_period("M").nunique(), "years_with_observations": grp.Arrival_Date.dt.year.nunique(), "continuity_observation": "recent_reporting_gap" if len(dates) and (pd.Timestamp.now().normalize()-latest).days > 30 else "long_historical_gap_present" if len(differences) and differences.max() >= 90 else "intermittent_reporting"}
        coverage.append(rec)
        conflict_grp = grp.loc[grp._conflict]
        # Descriptive charts can exclude every ambiguous key; no price resolution is implied.
        clean_grp = grp.loc[~grp._conflict & grp._valid_price]
        clean_dates = clean_grp.Arrival_Date.drop_duplicates()
        desc_ok = len(clean_grp) >= DESCRIPTIVE_MIN_ROWS and len(clean_dates) >= 2 and (clean_dates.max()-clean_dates.min()).days >= DESCRIPTIVE_MIN_SPAN_DAYS
        desc.append({**rec, "conflicts_excluded_in_full": True, "valid_conflict_free_observations": len(clean_grp), "descriptive_ready": bool(desc_ok), "classification": "suitable_for_historical_visualization" if desc_ok else "research_candidate_only", "criterion": f">={DESCRIPTIVE_MIN_ROWS} conflict-free valid rows spanning >={DESCRIPTIVE_MIN_SPAN_DAYS} days"})
        for horizon in (1, 7):
            series = clean.loc[(clean.Market == market) & (clean.Variety == variety)].sort_values("Arrival_Date").drop_duplicates("Arrival_Date", keep=False).copy()
            targets = series[["Arrival_Date", "Modal_Price"]].copy()
            targets["target_date"] = targets.Arrival_Date + pd.Timedelta(horizon, unit="D")
            lookup = series.set_index("Arrival_Date").Modal_Price
            targets["target_price"] = targets.target_date.map(lookup)
            paired = targets.dropna(subset=["target_price"]).copy()
            labels, split = assign_series_splits(paired.rename(columns={"Arrival_Date":"Arrival_Date"}), horizon) if len(paired) else (pd.Series(dtype=str), {})
            split_counts = {name: int(labels.eq(name).sum()) for name in ("train", "validation", "test")}
            embargo_ok = bool(split and (pd.isna(split["validation_boundary"]) or split_counts["train"] == 0 or split["train_target_max"] < split["validation_boundary"]) and (pd.isna(split["test_boundary"]) or split_counts["validation"] == 0 or split["validation_target_max"] < split["test_boundary"]))
            months = int(paired.Arrival_Date.dt.month.nunique()) if len(paired) else 0
            years = int(paired.Arrival_Date.dt.year.nunique()) if len(paired) else 0
            ok = all(n >= MIN_SPLIT_ROWS for n in split_counts.values()) and embargo_ok and months >= 10 and years >= 2
            horizons[horizon].append({"market_exact": market, "variety_exact": variety, "horizon_days": horizon, "valid_conflict_free_source_dates": len(series), "exact_target_date_matches": len(paired), "no_exact_target_rows": len(series)-len(paired), "target_months_covered": months, "target_years_covered": years, "train_rows_after_embargo": split_counts["train"], "validation_rows_after_embargo": split_counts["validation"], "test_rows_after_embargo": split_counts["test"], "purged_train_rows": split.get("purged_train", 0), "purged_validation_rows": split.get("purged_validation", 0), "horizon_embargo_valid": embargo_ok, "predictive_experiment_eligible": bool(ok), "weather_based_experiment_eligible": False, "classification": "eligible_for_experimental_analysis" if ok else "insufficient_exact_targets_or_split_coverage", "conflict_policy": "exclude_every_date-market-variety key with multiple distinct source records"})

    conflicts = []
    for key, grp in data.loc[data._conflict].groupby(KEY, sort=True, dropna=False):
        raw = frame.copy()
        raw["Arrival_Date"] = pd.to_datetime(raw.Arrival_Date, dayfirst=True, errors="coerce").dt.normalize()
        variants = raw.loc[(raw.Arrival_Date == key[0]) & (raw.Market == key[1]) & (raw.Variety == key[2])]
        price_signatures = variants[[c for c in ("Min_Price", "Modal_Price", "Max_Price") if c in variants]].astype(str).drop_duplicates()
        varying = [c for c in variants.columns if variants[c].astype(str).nunique(dropna=False) > 1]
        duplicate_extra = 0
        if duplicate_rows is not None and not duplicate_rows.empty and {"Market", "Variety", "Arrival_Date", "exact_duplicate_count"}.issubset(duplicate_rows.columns):
            dupe_match = duplicate_rows[(duplicate_rows.Market.astype(str) == str(key[1])) & (duplicate_rows.Variety.astype(str) == str(key[2])) & (duplicate_rows.Arrival_Date.astype(str) == key[0].strftime("%d/%m/%Y"))]
            if len(dupe_match):
                duplicate_extra = int((pd.to_numeric(dupe_match.exact_duplicate_count, errors="coerce").fillna(1) - 1).sum())
        conflicts.append({"arrival_date": key[0].date().isoformat(), "market_exact": key[1], "variety_exact": key[2], "distinct_variants": len(variants), "distinct_price_signatures": len(price_signatures), "varying_source_fields": ";".join(varying), "price_conflict": len(price_signatures) > 1, "grade_varies": "Grade" in varying, "market_varies_within_exact_key": "Market" in varying, "variety_varies_within_exact_key": "Variety" in varying, "exact_duplicate_api_rows_for_variants": duplicate_extra, "resolution": "unresolved; all variants excluded from forecasting"})
    dup = pd.DataFrame()
    if duplicate_rows is not None and not duplicate_rows.empty:
        dup = duplicate_rows.copy()
        dup["extra_source_rows"] = pd.to_numeric(dup.exact_duplicate_count, errors="coerce").fillna(1).astype(int)-1
    # Similar labels are surfaced for review only; they are never combined.
    labels = sorted(data.Market.dropna().astype(str).unique())
    transitions=[]
    for left in labels:
        for right in labels:
            if left < right and left.removesuffix(" APMC") == right.removesuffix(" APMC") and left != right:
                left_dates = set(data.loc[data.Market.eq(left), "Arrival_Date"].dt.date)
                right_dates = set(data.loc[data.Market.eq(right), "Arrival_Date"].dt.date)
                transitions.append({"market_label_a":left,"market_label_b":right,"shared_normalized_name":left.removesuffix(" APMC"),"overlapping_observation_dates":len(left_dates & right_dates),"nonoverlapping_dates_a":len(left_dates-right_dates),"nonoverlapping_dates_b":len(right_dates-left_dates),"merged":False,"assessment":"possible label family only; overlap does not establish equivalence; exact market series remain separate"})
    return {"series_level_coverage":pd.DataFrame(coverage), "missing_date_continuity":pd.DataFrame(gaps), "conflict_investigation":pd.DataFrame(conflicts), "duplicate_analysis":dup, "descriptive_readiness":pd.DataFrame(desc), "horizon_1_day_readiness":pd.DataFrame(horizons[1]), "horizon_7_day_readiness":pd.DataFrame(horizons[7]), "market_label_transitions":pd.DataFrame(transitions)}


def generate_reports(pilot_dir: Path = PILOT_DIR) -> dict[str, pd.DataFrame]:
    pilot_dir = Path(pilot_dir)
    reports = analyze(_load(pilot_dir / "historical_observations.csv"), pd.read_csv(pilot_dir / "exact_duplicate_records.csv", dtype=str, keep_default_na=False))
    for name, frame in reports.items():
        frame.to_csv(pilot_dir / f"{name}.csv", index=False)
    weather = {"status":"unmapped", "agricultural_evidence":"Nadia onion top-five growing blocks listed in the official West Bengal Food Processing Industries Survey; vintage/rank unresolved", "candidate_blocks":["Karimpur-I","Chapra","Krishnaganj","Nakashipara","Krishnagar-I"], "boundary_source":{"name":"NATMO Nadia District Planning Map Series", "url":"https://www.geoportal.natmo.gov.in/dataset/nadia", "metadata_claim":"geographical features and administrative boundaries/blocks", "limitation":"catalog metadata and map service identified, but no validated downloadable block geometry acquired for this audit"}, "weather_grid":"NASA POWER point grid cannot be selected reproducibly without defensible block/field coordinates", "coordinates":None, "production_location_separate_from_market":True, "market_locations_used_as_weather_proxies":False, "conclusion":"No verified agricultural location or coordinate was established; retain unmapped status."}
    (pilot_dir / "weather_mapping_investigation.json").write_text(json.dumps(weather, indent=2)+"\n", encoding="utf-8")
    conflict_frame = reports["conflict_investigation"]
    price_conflicts = int(conflict_frame["price_conflict"].sum()) if "price_conflict" in conflict_frame else 0
    conflict_duplicate_extras = int(conflict_frame["exact_duplicate_api_rows_for_variants"].sum()) if "exact_duplicate_api_rows_for_variants" in conflict_frame else 0
    summary = {"series_reviewed":len(reports["series_level_coverage"]), "descriptive_suitable":int(reports["descriptive_readiness"].descriptive_ready.sum()), "one_day_experiment_eligible":int(reports["horizon_1_day_readiness"].predictive_experiment_eligible.sum()), "seven_day_experiment_eligible":int(reports["horizon_7_day_readiness"].predictive_experiment_eligible.sum()), "conflicting_keys":len(conflict_frame), "conflicts_with_price_variation":price_conflicts, "extra_exact_api_rows_for_conflicting_variants":conflict_duplicate_extras, "series_with_gaps":int(reports["series_level_coverage"].largest_gap_days_between_observations.gt(1).sum()), "weather_mapping_status":"unmapped", "method":"Exact market and variety labels; ambiguous keys excluded; exact calendar target matches; chronological 70/15/15 split with horizon embargo; 30 rows minimum per split, >=10 target months and >=2 years."}
    (pilot_dir / "final_qualification_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    return reports


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir",type=Path,default=PILOT_DIR)
    generate_reports(parser.parse_args().pilot_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
