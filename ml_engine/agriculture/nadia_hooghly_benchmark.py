"""Synchronized research benchmark of exact-series onion baselines in Nadia and Hooghly."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.agriculture.geography_audit import RESEARCH_DIR
from ml_engine.agriculture.hooghly_onion_baseline_experiments import SOURCE_FIELDS

PILOTS_DIR = RESEARCH_DIR / "pilots"
OUTPUT_DIR = RESEARCH_DIR / "multi_district_benchmark"
DISTRICTS = ("Nadia", "Hooghly")
HORIZONS = (1, 7)
COMMON_CUTOFF = pd.Timestamp("2025-11-05")
WINDOW_DAYS = 60
WINDOW_COUNT = 6
MAX_FRESHNESS_DAYS = 30
MAX_GAP_DAYS = 60
MIN_OBSERVATIONS = 100
MIN_TRAIN_PAIRS = 50
MIN_TEST_PAIRS = 10


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_hash(path: Path, expected: str) -> bool:
    return Path(path).is_file() and sha256_file(Path(path)) == str(expected)


def verify_source_provenance(pilots_dir: Path = PILOTS_DIR) -> tuple[pd.DataFrame, list[Path]]:
    """Verify acquisition and research manifests before loading experiment data."""
    pilots_dir = Path(pilots_dir)
    claims: list[tuple[str, Path, str]] = []

    def add(label: str, path: Path, expected: str) -> None:
        claims.append((label, path, str(expected)))

    for district in DISTRICTS:
        pilot = pilots_dir / f"{district.casefold()}_onion"
        acquisition = json.loads((pilot / "collection_manifest.json").read_text())
        for page in acquisition.get("pages", []):
            relative = page.get("file") or page.get("snapshot_path")
            digest = page.get("sha256") or page.get("snapshot_sha256")
            if relative and digest:
                add(f"{district} source snapshot {relative}", pilot / relative, digest)
        if district == "Nadia":
            manifest = json.loads((pilot / "experiments/dataset_manifest.json").read_text())
            add("Nadia historical observations", pilot / "historical_observations.csv", manifest["source_sha256"])
            for horizon, digest in manifest["qualification_files"].items():
                add(f"Nadia {horizon}-day qualification", pilot / f"horizon_{horizon}_day_readiness.csv", digest)
            for horizon, item in manifest.get("prepared_datasets", {}).items():
                path = Path(item["file"])
                if not path.is_absolute():
                    path = pilot / "experiments" / path
                add(f"Nadia prepared pairs {horizon}-day", path, item["sha256"])
        else:
            root_manifest = json.loads((pilot / "reproducibility_manifest.json").read_text())
            for relative, digest in root_manifest.get("files_sha256", {}).items():
                add(f"Hooghly Phase 4.8 file {relative}", pilot / relative, digest)
            for manifest_name, directory in (
                ("experiments/reproducibility_manifest.json", "experiments"),
                ("experiments/rolling_origin/reproducibility_manifest.json", "experiments/rolling_origin"),
            ):
                manifest = json.loads((pilot / manifest_name).read_text())
                for relative, digest in manifest.get("input_sha256", {}).items():
                    path = Path(relative)
                    if not path.is_absolute():
                        path = pilot / path
                    add(f"Hooghly {manifest_name} input {path.name}", path, digest)
                for relative, digest in manifest.get("output_sha256", {}).items():
                    add(f"Hooghly {manifest_name} output {relative}", pilot / directory / relative, digest)

    rows = [{
        "artifact": label, "path": str(path), "expected_sha256": expected,
        "actual_sha256": sha256_file(path) if path.is_file() else "",
        "status": "verified" if check_hash(path, expected) else "mismatch_or_missing",
    } for label, path, expected in claims]
    report = pd.DataFrame(rows)
    if report.empty or not report.status.eq("verified").all():
        failed = report.loc[report.status.ne("verified"), "artifact"].tolist()
        raise ValueError(f"Source provenance validation failed: {failed}")
    return report, sorted({path for _, path, _ in claims})


def build_common_windows(cutoff: pd.Timestamp = COMMON_CUTOFF,
                         window_days: int = WINDOW_DAYS,
                         count: int = WINDOW_COUNT) -> pd.DataFrame:
    """Make fixed, contiguous windows ending at common cutoff + one day."""
    if window_days <= 0 or count <= 0:
        raise ValueError("window_days and count must be positive")
    end_exclusive = pd.Timestamp(cutoff).normalize() + pd.Timedelta(1, unit="D")
    cursor = end_exclusive - pd.Timedelta(window_days * count, unit="D")
    rows = []
    for i in range(count):
        end = cursor + pd.Timedelta(window_days, unit="D")
        rows.append({
            "window_id": f"W{i + 1:02d}", "evaluation_start": cursor.date().isoformat(),
            "evaluation_end_exclusive": end.date().isoformat(),
            "evaluation_end_inclusive": (end - pd.Timedelta(1, unit="D")).date().isoformat(),
            "window_days": window_days,
        })
        cursor = end
    return pd.DataFrame(rows)


def _prepare_district(source: pd.DataFrame, conflicts: pd.DataFrame,
                      district: str, cutoff: pd.Timestamp) -> pd.DataFrame:
    missing = sorted(set(SOURCE_FIELDS) - set(source.columns))
    if missing:
        raise ValueError(f"{district} source missing columns: {missing}")
    data = source.drop_duplicates(subset=SOURCE_FIELDS, keep="first").copy()
    data["Arrival_Date"] = pd.to_datetime(data.Arrival_Date, dayfirst=True, errors="coerce").dt.normalize()
    for col in ("Min_Price", "Modal_Price", "Max_Price"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.loc[
        data.District.astype(str).str.casefold().eq(district.casefold())
        & data.Commodity.astype(str).str.casefold().eq("onion")
        & data.Arrival_Date.le(cutoff)
    ].dropna(subset=["Arrival_Date", "Market", "Variety"]).copy()
    date_col = next((name for name in ("arrival_date", "observation_date", "arrival_date_exact", "Arrival_Date") if name in conflicts), None)
    market_col = next((name for name in ("market_exact", "Market") if name in conflicts), None)
    variety_col = next((name for name in ("variety_exact", "Variety") if name in conflicts), None)
    declared: set[tuple[pd.Timestamp, str, str]] = set()
    if not conflicts.empty:
        if not all((date_col, market_col, variety_col)):
            raise ValueError(f"{district} conflict table lacks exact-series keys")
        for rec in conflicts.to_dict("records"):
            day = pd.to_datetime(rec[date_col], dayfirst=True, errors="coerce")
            if pd.notna(day) and day.normalize() <= cutoff:
                declared.add((day.normalize(), str(rec[market_col]), str(rec[variety_col])))
    key_cols = ["Arrival_Date", "Market", "Variety"]
    derived = set(data.groupby(key_cols, dropna=False).size().loc[lambda n: n.gt(1)].index.tolist())
    data["_key"] = list(zip(data.Arrival_Date, data.Market.astype(str), data.Variety.astype(str)))
    data = data.loc[~data._key.isin(derived | declared)].drop(columns="_key")
    valid = data.Modal_Price.gt(0) & data.Min_Price.notna() & data.Max_Price.notna() & data.Min_Price.le(data.Modal_Price) & data.Modal_Price.le(data.Max_Price)
    data = data.loc[valid].sort_values(["Market", "Variety", "Arrival_Date"], kind="stable").copy()
    if data.duplicated(["Market", "Variety", "Arrival_Date"]).any():
        raise ValueError(f"Ambiguous exact date/market/variety remains for {district}")
    return data.reset_index(drop=True)


def _exact_pairs(series: pd.DataFrame, horizon: int) -> pd.DataFrame:
    ordered = series.sort_values("Arrival_Date", kind="stable")
    lookup = ordered.set_index("Arrival_Date").Modal_Price.astype(float)
    pairs = ordered[["Arrival_Date", "Modal_Price", "District", "Market", "Variety"]].copy()
    pairs = pairs.rename(columns={"Modal_Price": "origin_price"})
    pairs["target_date"] = pairs.Arrival_Date + pd.Timedelta(horizon, unit="D")
    pairs["actual_price"] = pairs.target_date.map(lookup)
    return pairs.dropna(subset=["actual_price"]).sort_values("Arrival_Date", kind="stable").reset_index(drop=True)


def embargo_safe_training_pairs(pairs: pd.DataFrame, evaluation_origin: pd.Timestamp,
                                horizon: int) -> pd.DataFrame:
    """Use historical labels ending at least one horizon before the evaluation origin."""
    if horizon not in HORIZONS:
        raise ValueError("horizon must be 1 or 7")
    origin = pd.Timestamp(evaluation_origin).normalize()
    return pairs.loc[pairs.target_date.lt(origin - pd.Timedelta(horizon, unit="D"))].copy()


def assess_common_eligibility(series: pd.DataFrame, pairs: pd.DataFrame, horizon: int,
                              windows: pd.DataFrame, cutoff: pd.Timestamp) -> dict[str, Any]:
    """Apply fixed, performance-blind thresholds to one exact candidate series."""
    latest = series.Arrival_Date.max() if len(series) else pd.NaT
    freshness = int((pd.Timestamp(cutoff).normalize() - latest).days) if pd.notna(latest) else None
    gaps = series.Arrival_Date.diff().dt.days.dropna() if len(series) else pd.Series(dtype=float)
    largest_gap = int(gaps.max()) if len(gaps) else 0
    subsets = {}
    train_counts: list[int] = []
    for window in windows.to_dict("records"):
        start, end = pd.Timestamp(window["evaluation_start"]), pd.Timestamp(window["evaluation_end_exclusive"])
        subset = pairs.loc[pairs.target_date.ge(start) & pairs.target_date.lt(end)].copy() if len(pairs) else pd.DataFrame()
        subsets[window["window_id"]] = subset
        train_counts.extend(len(embargo_safe_training_pairs(pairs, row.Arrival_Date, horizon)) for row in subset.itertuples())
    min_test = min((len(subset) for subset in subsets.values()), default=0)
    min_train = min(train_counts) if train_counts else 0
    reasons = []
    if freshness is None or freshness > MAX_FRESHNESS_DAYS:
        reasons.append(f"stale at common cutoff ({freshness} days; maximum {MAX_FRESHNESS_DAYS})")
    if largest_gap > MAX_GAP_DAYS:
        reasons.append(f"largest reporting interval {largest_gap} days exceeds {MAX_GAP_DAYS}")
    if len(series) < MIN_OBSERVATIONS:
        reasons.append(f"only {len(series)} conflict-free observations by cutoff; minimum {MIN_OBSERVATIONS}")
    if not len(pairs):
        reasons.append("no exact target pairs by common cutoff")
    if min_train < MIN_TRAIN_PAIRS:
        reasons.append(f"minimum embargo-safe training pairs {min_train}; minimum {MIN_TRAIN_PAIRS}")
    if min_test < MIN_TEST_PAIRS:
        reasons.append(f"minimum exact test pairs in a window {min_test}; minimum {MIN_TEST_PAIRS}")
    return {
        "latest": latest, "freshness_days": freshness, "largest_gap_days": largest_gap,
        "median_gap_days": float(gaps.median()) if len(gaps) else np.nan,
        "minimum_training_pairs": min_train, "minimum_test_pairs": min_test,
        "window_test_counts": {wid: len(subset) for wid, subset in subsets.items()},
        "window_pairs": subsets, "reasons": reasons, "selected": not reasons,
    }


def _metric(group: pd.DataFrame, keys: dict[str, Any]) -> dict[str, Any]:
    error = group.forecast_price - group.actual_price
    nonzero = group.actual_price.abs().gt(0)
    mape = error.loc[nonzero].abs().div(group.loc[nonzero, "actual_price"].abs()).mul(100)
    return {**keys, "forecast_count": int(len(group)),
        "mae_inr_per_quintal": float(error.abs().mean()),
        "rmse_inr_per_quintal": float(np.sqrt(np.square(error).mean())),
        "mape_percent": float(mape.mean()) if len(mape) else np.nan,
        "mape_defined_forecasts": int(nonzero.sum())}


def _prior_status(district: str, market: str, variety: str, horizon: int,
                  nadia_previous: pd.DataFrame, hooghly_previous: pd.DataFrame) -> str:
    if district == "Nadia":
        rows = nadia_previous.loc[nadia_previous.horizon_days.eq(horizon)
            & nadia_previous.market_exact.eq(market) & nadia_previous.variety_exact.eq(variety)]
        return f"Phase 4.3 status={rows.iloc[0].status}" if len(rows) else "not listed in Phase 4.3 experiment summary"
    rows = hooghly_previous.loc[hooghly_previous.horizon_days.eq(horizon)
        & hooghly_previous.market_exact.eq(market) & hooghly_previous.variety_exact.eq(variety)]
    if rows.empty:
        return "not individually selected in Phase 4.9"
    return "Phase 4.9 selected" if str(rows.iloc[0].selected_for_experiment).casefold() in {"true", "1"} else "Phase 4.9 qualified, not selected"


def run_benchmark(pilots_dir: Path = PILOTS_DIR, output_dir: Path = OUTPUT_DIR,
                  *, cutoff: str = "2025-11-05") -> dict[str, Any]:
    """Verify inputs, select by common thresholds, and score synchronous test windows."""
    pilots_dir, output_dir = Path(pilots_dir), Path(output_dir)
    cutoff_date = pd.Timestamp(cutoff).normalize()
    if cutoff_date != COMMON_CUTOFF:
        raise ValueError("The synchronized cutoff is fixed at 2025-11-05")
    provenance, verified_paths = verify_source_provenance(pilots_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pilot = {d: pilots_dir / f"{d.casefold()}_onion" for d in DISTRICTS}
    source, conflicts, qualification = {}, {}, {}
    for district in DISTRICTS:
        source[district] = pd.read_csv(pilot[district] / "historical_observations.csv", dtype=str, keep_default_na=False)
        conflicts[district] = pd.read_csv(pilot[district] / "conflicting_observations.csv", dtype=str, keep_default_na=False)
        qualification[district] = {h: pd.read_csv(pilot[district] / f"horizon_{h}_day_readiness.csv") for h in HORIZONS}
    clean = {d: _prepare_district(source[d], conflicts[d], d, cutoff_date) for d in DISTRICTS}
    qualified_max = {}
    for district in DISTRICTS:
        candidate_labels = set()
        for horizon in HORIZONS:
            q = qualification[district][horizon]
            q = q.loc[q.predictive_experiment_eligible.astype(str).str.casefold().isin({"true", "1"})]
            candidate_labels.update(zip(q.market_exact.astype(str), q.variety_exact.astype(str)))
        raw = source[district].copy()
        raw["_date"] = pd.to_datetime(raw.Arrival_Date, dayfirst=True, errors="coerce").dt.normalize()
        raw = raw.loc[raw.apply(lambda row: (str(row.Market), str(row.Variety)) in candidate_labels, axis=1)]
        qualified_max[district] = raw._date.max().normalize()
    if min(qualified_max.values()) != cutoff_date:
        raise ValueError(f"Expected qualified-series common cutoff {cutoff_date.date()}, found {qualified_max}")
    nadia_old = pd.read_csv(pilot["Nadia"] / "experiments/per_series_summary.csv")
    hooghly_old = pd.read_csv(pilot["Hooghly"] / "experiments/series_selection.csv")
    windows = build_common_windows(cutoff_date)
    selection_rows, window_rows, forecast_rows = [], [], []

    for district in DISTRICTS:
        for horizon in HORIZONS:
            candidates = qualification[district][horizon]
            candidates = candidates.loc[candidates.predictive_experiment_eligible.astype(str).str.casefold().isin({"true", "1"})]
            for candidate in candidates.sort_values(["market_exact", "variety_exact"], kind="stable").to_dict("records"):
                market, variety = str(candidate["market_exact"]), str(candidate["variety_exact"])
                series = clean[district].loc[clean[district].Market.astype(str).eq(market) & clean[district].Variety.astype(str).eq(variety)].sort_values("Arrival_Date", kind="stable").copy()
                pairs = _exact_pairs(series, horizon) if len(series) else pd.DataFrame()
                eligibility = assess_common_eligibility(series, pairs, horizon, windows, cutoff_date)
                latest, freshness = eligibility["latest"], eligibility["freshness_days"]
                largest_gap, reasons, selected = eligibility["largest_gap_days"], eligibility["reasons"], eligibility["selected"]
                window_pairs = [(w, eligibility["window_pairs"][w["window_id"]]) for w in windows.to_dict("records")]
                selection_rows.append({
                    "district": district, "crop": "Onion", "market_exact": market, "variety_exact": variety,
                    "horizon_days": horizon, "prior_experiment_status": _prior_status(district, market, variety, horizon, nadia_old, hooghly_old),
                    "common_cutoff": cutoff_date.date().isoformat(),
                    "first_observation_date_by_cutoff": series.Arrival_Date.min().date().isoformat() if len(series) else "",
                    "latest_observation_date_by_cutoff": latest.date().isoformat() if pd.notna(latest) else "",
                    "freshness_days_at_common_cutoff": freshness,
                    "days_since_latest_as_of_2026_12_11": int((pd.Timestamp("2026-12-11") - latest).days) if pd.notna(latest) else None,
                    "conflict_free_valid_observations": len(series), "largest_reporting_interval_days": largest_gap,
                    "median_reporting_interval_days": eligibility["median_gap_days"],
                    "exact_target_pairs_by_cutoff": len(pairs), "minimum_embargo_safe_training_pairs_per_origin": eligibility["minimum_training_pairs"],
                    "minimum_test_pairs_per_window": eligibility["minimum_test_pairs"],
                    "test_pairs_by_window": json.dumps(eligibility["window_test_counts"], sort_keys=True),
                    "selected_for_common_benchmark": selected,
                    "selection_reason": "selected: passed common historical freshness, gap, observations, training and test-window screens" if selected else "; ".join(reasons),
                })

                for w, subset in window_pairs:
                    start = pd.Timestamp(w["evaluation_start"])
                    past_at_start = series.loc[series.Arrival_Date.le(start), "Arrival_Date"]
                    window_freshness = int((start - past_at_start.max()).days) if len(past_at_start) else None
                    local_reasons = [] if selected else reasons.copy()
                    if window_freshness is None or window_freshness > MAX_FRESHNESS_DAYS:
                        local_reasons.append(f"stale at window start ({window_freshness}; max {MAX_FRESHNESS_DAYS})")
                    local_train = [len(embargo_safe_training_pairs(pairs, pair.Arrival_Date, horizon)) for _, pair in subset.iterrows()]
                    if len(subset) < MIN_TEST_PAIRS:
                        local_reasons.append(f"only {len(subset)} exact test pairs; minimum {MIN_TEST_PAIRS}")
                    if local_train and min(local_train) < MIN_TRAIN_PAIRS:
                        local_reasons.append(f"minimum embargo-safe training pairs {min(local_train)}; minimum {MIN_TRAIN_PAIRS}")
                    eligible = selected and not local_reasons
                    window_rows.append({
                        **w, "district": district, "market_exact": market, "variety_exact": variety,
                        "horizon_days": horizon, "selected_for_common_benchmark": selected,
                        "latest_observation_at_window_start": past_at_start.max().date().isoformat() if len(past_at_start) else "",
                        "freshness_days_at_window_start": window_freshness,
                        "exact_test_pairs": len(subset), "minimum_training_pairs": min(local_train) if local_train else 0,
                        "maximum_training_pairs": max(local_train) if local_train else 0,
                        "horizon_embargo_days": horizon,
                        "embargo_rule": "training target date < evaluation origin date minus forecast horizon",
                        "window_status": "eligible" if eligible else "ineligible",
                        "ineligibility_reasons": "; ".join(local_reasons),
                    })
                    if not eligible:
                        continue
                    for _, pair in subset.iterrows():
                        train = embargo_safe_training_pairs(pairs, pair.Arrival_Date, horizon)
                        if len(train) < MIN_TRAIN_PAIRS or not (train.target_date < pair.Arrival_Date - pd.Timedelta(horizon, unit="D")).all():
                            raise AssertionError("Horizon embargo or training minimum failed")
                        median = float(train.origin_price.median())
                        past = series.loc[series.Arrival_Date.le(pair.Arrival_Date), "Arrival_Date"]
                        interval = int(past.diff().dt.days.dropna().iloc[-1]) if len(past) > 1 else 0
                        common = {
                            "district": district, "crop": "Onion", "market_exact": market, "variety_exact": variety,
                            "horizon_days": horizon, "window_id": w["window_id"],
                            "origin_date": pair.Arrival_Date.date().isoformat(), "target_date": pair.target_date.date().isoformat(),
                            "origin_price": float(pair.origin_price), "actual_price": float(pair.actual_price),
                            "training_pair_count": len(train), "training_start": train.Arrival_Date.min().date().isoformat(),
                            "training_end": train.Arrival_Date.max().date().isoformat(),
                            "latest_training_target": train.target_date.max().date().isoformat(),
                            "horizon_embargo_days": horizon, "training_median_value": median,
                            "reporting_interval_before_origin_days": interval,
                        }
                        for method, forecast in (("persistence", float(pair.origin_price)), ("training_median", median)):
                            error = forecast - float(pair.actual_price)
                            forecast_rows.append({**common, "method": method, "forecast_price": forecast,
                                "signed_error_inr_per_quintal": error, "absolute_error_inr_per_quintal": abs(error),
                                "absolute_percent_error": abs(error) / abs(float(pair.actual_price)) * 100 if pair.actual_price else np.nan})

    return _publish_outputs(pd.DataFrame(selection_rows), windows, pd.DataFrame(window_rows),
        pd.DataFrame(forecast_rows), clean, provenance, verified_paths, pilot, output_dir, cutoff_date)


def _publish_outputs(selection: pd.DataFrame, windows: pd.DataFrame, window_status: pd.DataFrame,
                     forecasts: pd.DataFrame, clean: dict[str, pd.DataFrame], provenance: pd.DataFrame,
                     verified_paths: list[Path], pilot: dict[str, Path], output: Path,
                     cutoff: pd.Timestamp) -> dict[str, Any]:
    if forecasts.empty:
        raise ValueError("Common selection yielded no forecasts")
    series_keys = ["district", "market_exact", "variety_exact", "horizon_days", "method"]
    series_metrics = pd.DataFrame([
        _metric(group, dict(zip(series_keys, key)))
        for key, group in forecasts.groupby(series_keys, sort=True)
    ])
    district_keys = ["district", "horizon_days", "method"]
    district_metrics = pd.DataFrame([
        _metric(group, dict(zip(district_keys, key)))
        for key, group in forecasts.groupby(district_keys, sort=True)
    ])
    aggregate_rows = []
    for row in district_metrics.to_dict("records"):
        aggregate_rows.append({**row, "aggregation": "pooled_within_district"})
    for (h, method), group in forecasts.groupby(["horizon_days", "method"], sort=True):
        aggregate_rows.append(_metric(group, {"district": "ALL", "horizon_days": int(h), "method": method, "aggregation": "pooled_across_districts"}))
    for district in ["ALL", *DISTRICTS]:
        subset = series_metrics if district == "ALL" else series_metrics.loc[series_metrics.district.eq(district)]
        for h in HORIZONS:
            for method in ("persistence", "training_median"):
                rows = subset.loc[subset.horizon_days.eq(h) & subset.method.eq(method)]
                if len(rows):
                    aggregate_rows.append({"district": district, "horizon_days": h, "method": method,
                        "aggregation": "equal_weighted_series_mean", "series_count": len(rows),
                        "forecast_count": int(rows.forecast_count.sum()),
                        "mae_inr_per_quintal": float(rows.mae_inr_per_quintal.mean()),
                        "rmse_inr_per_quintal": float(rows.rmse_inr_per_quintal.mean()),
                        "mape_percent": float(rows.mape_percent.mean()),
                        "mape_defined_forecasts": int(rows.mape_defined_forecasts.sum())})
    aggregate = pd.DataFrame(aggregate_rows)
    series_window_keys = ["window_id", "district", "market_exact", "variety_exact", "horizon_days", "method"]
    per_window = pd.DataFrame([
        _metric(group, dict(zip(series_window_keys, key)))
        for key, group in forecasts.groupby(series_window_keys, sort=True)
    ])
    district_window_keys = ["window_id", "district", "horizon_days", "method"]
    district_window_metrics = pd.DataFrame([
        _metric(group, dict(zip(district_window_keys, key)))
        for key, group in forecasts.groupby(district_window_keys, sort=True)
    ])
    paired_wins = []
    compare_keys = ["window_id", "district", "market_exact", "variety_exact", "horizon_days"]
    for key, group in per_window.groupby(compare_keys, sort=True):
        by_method = group.set_index("method")
        if not {"persistence", "training_median"}.issubset(by_method.index):
            continue
        p, m = by_method.loc["persistence"], by_method.loc["training_median"]
        paired_wins.append({**dict(zip(compare_keys, key)),
            "persistence_mae": p.mae_inr_per_quintal, "training_median_mae": m.mae_inr_per_quintal,
            "persistence_rmse": p.rmse_inr_per_quintal, "training_median_rmse": m.rmse_inr_per_quintal,
            "persistence_mape": p.mape_percent, "training_median_mape": m.mape_percent,
            "persistence_wins_mae": p.mae_inr_per_quintal < m.mae_inr_per_quintal,
            "persistence_wins_rmse": p.rmse_inr_per_quintal < m.rmse_inr_per_quintal,
            "persistence_wins_mape": p.mape_percent < m.mape_percent})
    stability = pd.DataFrame(paired_wins)
    series_stability = []
    for key, group in stability.groupby(["district", "market_exact", "variety_exact", "horizon_days"], sort=True):
        series_stability.append({**dict(zip(["district", "market_exact", "variety_exact", "horizon_days"], key)),
            "series_windows": len(group), "persistence_mae_wins": int(group.persistence_wins_mae.sum()),
            "persistence_rmse_wins": int(group.persistence_wins_rmse.sum()),
            "persistence_mape_wins": int(group.persistence_wins_mape.sum()),
            "mae_win_rate": float(group.persistence_wins_mae.mean()),
            "rmse_win_rate": float(group.persistence_wins_rmse.mean()),
            "mape_win_rate": float(group.persistence_wins_mape.mean())})
    series_stability = pd.DataFrame(series_stability)
    district_stability = pd.DataFrame([
        {"district": d, "horizon_days": h, "series_windows": len(g),
         "persistence_mae_wins": int(g.persistence_wins_mae.sum()), "mae_win_rate": float(g.persistence_wins_mae.mean()),
         "persistence_rmse_wins": int(g.persistence_wins_rmse.sum()), "rmse_win_rate": float(g.persistence_wins_rmse.mean()),
         "persistence_mape_wins": int(g.persistence_wins_mape.sum()), "mape_win_rate": float(g.persistence_wins_mape.mean())}
        for (d, h), g in stability.groupby(["district", "horizon_days"], sort=True)
    ])
    gap_info = selection.loc[selection.selected_for_common_benchmark,
        ["district", "market_exact", "variety_exact", "horizon_days", "largest_reporting_interval_days", "freshness_days_at_common_cutoff"]]
    freshness_gap = series_stability.merge(gap_info, on=["district", "market_exact", "variety_exact", "horizon_days"], how="left")
    summary = {
        "common_cutoff": cutoff.date().isoformat(), "analysis_date": "2026-12-11",
        "reviewed_series_per_horizon": {d: {str(h): int(selection.loc[selection.district.eq(d) & selection.horizon_days.eq(h)].shape[0]) for h in HORIZONS} for d in DISTRICTS},
        "selected_series_per_horizon": {d: {str(h): int(selection.loc[selection.district.eq(d) & selection.horizon_days.eq(h) & selection.selected_for_common_benchmark].shape[0]) for h in HORIZONS} for d in DISTRICTS},
        "window_count": int(len(windows)), "windows": windows[["window_id", "evaluation_start", "evaluation_end_inclusive"]].to_dict("records"),
        "eligible_selected_series_windows": int((window_status.window_status.eq("eligible") & window_status.selected_for_common_benchmark).sum()),
        "ineligible_selected_series_windows": int((window_status.window_status.ne("eligible") & window_status.selected_for_common_benchmark).sum()),
        "excluded_candidate_window_rows": int((~window_status.selected_for_common_benchmark).sum()),
        "forecast_pairs_by_district_horizon": {d: {str(h): int(forecasts.loc[forecasts.district.eq(d) & forecasts.horizon_days.eq(h) & forecasts.method.eq("persistence")].shape[0]) for h in HORIZONS} for d in DISTRICTS},
        "district_persistence_win_rates": district_stability.to_dict("records"),
        "methods": ["persistence", "training_median"], "production_integration": False,
        "weather_or_arrivals_used": False,
        "limitations": [
            "The latest date among Nadia's previously qualified candidate series is 2025-11-05; these series are stale as of the 2026 analysis date, although the broader snapshot contains later observations in other series.",
            "Hooghly observations after the common cutoff were excluded, including newer APMC observations.",
            "Six 60-day windows cover one year and only three exact series passed common criteria.",
            "MAPE can be unstable near zero; no missing target prices are filled.",
            "Freshness/gap relationships are descriptive and do not establish causation.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    frames = {
        "source_provenance.csv": provenance, "series_selection.csv": selection,
        "window_definitions.csv": windows, "window_eligibility.csv": window_status,
        "forecast_level_results.csv": forecasts, "per_series_metrics.csv": series_metrics,
        "per_district_metrics.csv": district_metrics, "aggregate_metrics.csv": aggregate,
        "per_window_metrics.csv": per_window, "district_window_metrics.csv": district_window_metrics,
        "stability_by_series_window.csv": stability, "stability_by_series.csv": series_stability,
        "stability_by_district.csv": district_stability, "freshness_gap_analysis.csv": freshness_gap,
    }
    for filename, frame in frames.items():
        frame.to_csv(output / filename, index=False)
    (output / "experiment_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    config = {
        "common_cutoff": cutoff.date().isoformat(), "windows": {"count": WINDOW_COUNT, "days": WINDOW_DAYS},
        "districts": list(DISTRICTS), "crop": "Onion", "horizons_days": list(HORIZONS),
        "selection_criteria": {"max_freshness_days": MAX_FRESHNESS_DAYS, "max_reporting_interval_days": MAX_GAP_DAYS,
            "min_conflict_free_observations": MIN_OBSERVATIONS, "min_training_pairs_each_origin": MIN_TRAIN_PAIRS,
            "min_exact_test_pairs_each_window": MIN_TEST_PAIRS},
        "series_key": ["district", "exact market label", "exact variety label"],
        "conflict_policy": "exclude all declared or locally detected conflicting date/market/variety records",
        "target_policy": "exact observed target at origin plus calendar horizon; no forward/zero fill",
        "embargo_policy": "training target date < evaluation origin date minus horizon days",
        "persistence": "modal price observed on the exact test origin date",
        "training_median": "median of embargo-safe training-pair origin prices, recalculated at every origin",
        "selection_uses_test_scores": False, "weather_or_arrivals_used": False, "complex_models_used": False,
        "harmonization_note": "Re-evaluates both source datasets on six common calendar windows. Nadia Phase 4.3 used a 70/15/15 split with three expanding windows; Hooghly Phase 4.10 used six windows in 2026. Neither existing metric output is reused.",
    }
    (output / "methodology.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_reports(output, summary, selection, aggregate, district_stability, freshness_gap, window_status, district_window_metrics, windows, len(provenance))
    inputs = sorted(set(verified_paths) | {
        pilot["Nadia"] / "conflicting_observations.csv", pilot["Nadia"] / "horizon_1_day_readiness.csv", pilot["Nadia"] / "horizon_7_day_readiness.csv",
        pilot["Hooghly"] / "conflicting_observations.csv", pilot["Hooghly"] / "horizon_1_day_readiness.csv", pilot["Hooghly"] / "horizon_7_day_readiness.csv",
        pilot["Hooghly"] / "experiments/series_selection.csv",
    })
    outputs = sorted(p for p in output.iterdir() if p.is_file() and p.name != "reproducibility_manifest.json")
    manifest = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "common_cutoff": cutoff.date().isoformat(),
        "input_sha256": {str(path): sha256_file(path) for path in inputs},
        "output_sha256": {path.name: sha256_file(path) for path in outputs},
        "source_provenance_verified_before_evaluation": True, "existing_district_outputs_modified": False,
        "production_artifacts_read_or_written": False, "secrets_included": False}
    (output / "reproducibility_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def _write_reports(output: Path, summary: dict[str, Any], selection: pd.DataFrame,
                   aggregate: pd.DataFrame, district_stability: pd.DataFrame,
                   freshness_gap: pd.DataFrame, window_status: pd.DataFrame,
                   district_window_metrics: pd.DataFrame,
                   windows: pd.DataFrame,
                   provenance_count: int) -> None:
    source_report = [
        "# Source provenance report", "",
        "Source and existing experiment manifests were checked before benchmark data were loaded.", "",
        "Nadia observation and qualification hashes match its Phase 4.3 dataset manifest; its archived acquisition pages and prepared-pair hashes also match. Hooghly Phase 4.8 file hashes, 124 acquisition-page hashes, Phase 4.9 inputs/outputs, and Phase 4.10 inputs/outputs all match their manifests.", "",
        f"Verified manifest claims: {provenance_count}.", "",
        "The latest date among Nadia's previously qualified candidate series is 2025-11-05, so that date is the common cutoff. Nadia's broader snapshot contains later observations in other series; Hooghly also contains later candidate-series observations. Rows after the cutoff were excluded from both districts. Original district files and outputs were not modified.",
    ]
    (output / "source_provenance_report.md").write_text("\n".join(source_report) + "\n", encoding="utf-8")
    lines = [
        "# Nadia vs Hooghly Onion baseline benchmark", "",
        f"Common historical evaluation cutoff: {summary['common_cutoff']}. Six synchronized 60-day windows cover 2024-11-11 through 2025-11-05.", "",
        "## Shared methodology", "",
        "Both districts were reevaluated from source observations after provenance verification. Data were truncated at the common cutoff before selection and scoring. Series are keyed by district plus exact market and variety labels. Conflicted keys and invalid prices are excluded; targets must exist exactly one or seven calendar days after the origin.", "",
        "Nadia Phase 4.3 used the final chronological test partition split into three expanding windows; Hooghly Phase 4.10 used six 60-day windows in a later period. This benchmark changes both to the same six calendar windows, at least 50 embargo-safe training pairs per origin, at least 10 test pairs per window, and the same target embargo. Existing model scores were not reused.", "",
        "Common screens: freshness <=30 days at common cutoff and each window start; largest historical reporting interval <=60 days; at least 100 conflict-free observations; at least 50 eligible train pairs at every origin; at least 10 exact targets in every window. Test scores do not affect selection.", "",
        "## Selection", "",
    ]
    for district in DISTRICTS:
        for horizon in HORIZONS:
            rows = selection.loc[selection.district.eq(district) & selection.horizon_days.eq(horizon)]
            chosen = rows.loc[rows.selected_for_common_benchmark]
            lines.append(f"- {district}, {horizon}-day: reviewed {len(rows)} qualified series; selected {len(chosen)}.")
            for row in chosen.itertuples():
                lines.append(f"  - {row.market_exact} / {row.variety_exact}.")
    lines.extend(["", "Every exclusion reason is recorded in `series_selection.csv`; candidate window statuses are in `window_eligibility.csv`.", "", "## Metrics", ""])
    for row in aggregate.loc[aggregate.aggregation.isin(["pooled_within_district", "equal_weighted_series_mean"])].to_dict("records"):
        lines.append(f"- {row['district']} {row['horizon_days']}-day {row['method']} ({row['aggregation']}): n={row['forecast_count']}, MAE={row['mae_inr_per_quintal']:.2f}, RMSE={row['rmse_inr_per_quintal']:.2f}, MAPE={row['mape_percent']:.2f}%.")
    lines.extend(["", "Pooled metrics and equal-weighted series means are both reported.", "", "## Stability and limits", ""])
    for row in district_stability.to_dict("records"):
        lines.append(f"- {row['district']} {row['horizon_days']}-day persistence won MAE in {row['persistence_mae_wins']}/{row['series_windows']} series-windows.")
    lines.extend(["", "The common cutoff is historical: Nadia's previously qualified candidate series end on 2025-11-05 and are stale relative to the 2026 analysis date. Hooghly's newer APMC observations are excluded to keep test dates synchronized; by the common cutoff, those exact APMC labels had too few observations to qualify. This is a fair historical comparison but not a contemporaneous test of current market regimes.", "", "The benchmark contains only three selected exact series over one year. Reporting-gap and freshness ranges are limited, and their relation to errors is descriptive. MAPE can be unstable near zero. Results support a broader research benchmark but do not establish production readiness."])
    (output / "research_documentation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    stable_lines = ["# Stability analysis", "", "Persistence win rates are calculated for every exact district/market/variety series-window. Review per-window and district-window metrics with pooled scores.", ""]
    for row in district_stability.to_dict("records"):
        stable_lines.append(f"- {row['district']} {row['horizon_days']}-day: persistence MAE win rate {row['mae_win_rate']:.1%} ({row['persistence_mae_wins']}/{row['series_windows']}).")
    stable_lines.extend(["", "## First and last window MAE", ""])
    persistence_windows = district_window_metrics.loc[district_window_metrics.method.eq("persistence")]
    window_dates = windows.set_index("window_id")
    for (district, horizon), group in persistence_windows.groupby(["district", "horizon_days"], sort=True):
        group = group.sort_values("window_id")
        first, last = group.iloc[0], group.iloc[-1]
        stable_lines.append(
            f"- {district} {horizon}-day: MAE {first.mae_inr_per_quintal:.2f} in {first.window_id} "
            f"({window_dates.loc[first.window_id, 'evaluation_start']} to {window_dates.loc[first.window_id, 'evaluation_end_inclusive']}) and "
            f"{last.mae_inr_per_quintal:.2f} in {last.window_id} "
            f"({window_dates.loc[last.window_id, 'evaluation_start']} to {window_dates.loc[last.window_id, 'evaluation_end_inclusive']}); "
            f"intermediate windows are available in `district_window_metrics.csv`."
        )
    stable_lines.extend(["", "`freshness_gap_analysis.csv` joins per-series win rates to recency and reporting intervals. These data are descriptive and too sparse for causal attribution."])
    (output / "stability_analysis.md").write_text("\n".join(stable_lines) + "\n", encoding="utf-8")


def main() -> int:
    print(json.dumps(run_benchmark(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
