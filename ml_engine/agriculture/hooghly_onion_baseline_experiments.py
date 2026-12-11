"""Controlled persistence and train-median baselines for the Hooghly onion pilot."""
from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.agriculture.geography_audit import RESEARCH_DIR
from ml_engine.evaluation.apmc_split_strategy_audit import assign_series_splits

PILOT_DIR = RESEARCH_DIR / "pilots" / "hooghly_onion"
EXPERIMENT_DIR = PILOT_DIR / "experiments"
SOURCE_FIELDS = [
    "Arrival_Date", "Commodity", "Commodity_Code", "District", "Grade", "Market",
    "Max_Price", "Min_Price", "Modal_Price", "State", "Variety",
]
DEFAULT_MAX_AGE_DAYS = 30
DEFAULT_MAX_GAP_DAYS = 60
MIN_TEST_ROWS = 30


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")


def prepare_conflict_free_observations(
    observations: pd.DataFrame, conflicts: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Parse exact series and drop exact duplicates, invalid prices and every conflicted key."""
    missing = sorted(set(SOURCE_FIELDS) - set(observations.columns))
    if missing:
        raise ValueError(f"Historical observations missing columns: {', '.join(missing)}")
    data = observations.drop_duplicates(subset=SOURCE_FIELDS, keep="first").copy()
    data["Arrival_Date"] = pd.to_datetime(data.Arrival_Date, dayfirst=True, errors="coerce").dt.normalize()
    for col in ("Min_Price", "Modal_Price", "Max_Price"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["Arrival_Date", "Market", "Variety"]).copy()
    key = ["Arrival_Date", "Market", "Variety"]
    derived_conflicts = set(
        data.groupby(key, dropna=False).size().loc[lambda x: x.gt(1)].index.tolist()
    )
    declared: set[tuple[Any, str, str]] = set()
    if conflicts is not None and not conflicts.empty:
        date_col = "arrival_date" if "arrival_date" in conflicts else "arrival_date_exact"
        for row in conflicts.to_dict("records"):
            parsed = pd.to_datetime(row.get(date_col), dayfirst=True, errors="coerce")
            market = str(row.get("market_exact", row.get("Market", "")))
            variety = str(row.get("variety_exact", row.get("Variety", "")))
            if pd.notna(parsed):
                declared.add((parsed.normalize(), market, variety))
    data["_key"] = list(zip(data.Arrival_Date, data.Market.astype(str), data.Variety.astype(str)))
    all_conflicts = derived_conflicts | declared
    data = data.loc[~data._key.isin(all_conflicts)].drop(columns="_key")
    valid = (
        data.Modal_Price.gt(0) & data.Min_Price.notna() & data.Max_Price.notna()
        & data.Min_Price.le(data.Modal_Price) & data.Modal_Price.le(data.Max_Price)
    )
    data = data.loc[valid].sort_values(["Market", "Variety", "Arrival_Date"], kind="stable").copy()
    if data.duplicated(["Market", "Variety", "Arrival_Date"]).any():
        raise ValueError("Ambiguous duplicate observation key remains after conflict filtering")
    return data.reset_index(drop=True)


def exact_target_pairs(series: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    """Create origin/target rows only when the exact calendar target date is observed."""
    if horizon_days not in (1, 7):
        raise ValueError("horizon_days must be 1 or 7")
    ordered = series.sort_values("Arrival_Date", kind="stable").drop_duplicates("Arrival_Date", keep=False).copy()
    price_at_date = ordered.set_index("Arrival_Date").Modal_Price.astype(float)
    pairs = ordered[["Arrival_Date", "Modal_Price", "Market", "Variety"]].copy()
    pairs = pairs.rename(columns={"Modal_Price": "origin_modal_price"})
    pairs["target_date"] = pairs.Arrival_Date + pd.Timedelta(horizon_days, unit="D")
    pairs["target_modal_price"] = pairs.target_date.map(price_at_date)
    pairs = pairs.dropna(subset=["target_modal_price"]).copy()
    pairs["horizon_days"] = horizon_days
    return pairs.sort_values("Arrival_Date", kind="stable").reset_index(drop=True)


def _metric_record(group: pd.DataFrame, keys: dict[str, Any]) -> dict[str, Any]:
    error = group.forecast_price - group.actual_price
    nonzero = group.actual_price.abs().gt(0)
    mape = (error.loc[nonzero].abs() / group.loc[nonzero, "actual_price"].abs() * 100)
    return {
        **keys,
        "evaluated_forecasts": int(len(group)),
        "mae_inr_per_quintal": float(error.abs().mean()) if len(group) else np.nan,
        "rmse_inr_per_quintal": float(np.sqrt(np.square(error).mean())) if len(group) else np.nan,
        "mape_percent": float(mape.mean()) if len(mape) else np.nan,
        "mape_defined_forecasts": int(nonzero.sum()),
        "mape_limitation": "percentage errors are unstable near zero; undefined when actual price is zero",
    }


def select_and_evaluate(
    source: pd.DataFrame, conflicts: pd.DataFrame, coverage: pd.DataFrame,
    qualification: dict[int, pd.DataFrame], *, as_of_date: str,
    max_age_days: int = DEFAULT_MAX_AGE_DAYS, max_gap_days: int = DEFAULT_MAX_GAP_DAYS,
    min_test_rows: int = MIN_TEST_ROWS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Review each qualification-eligible series, select independently per horizon, score baselines."""
    clean = prepare_conflict_free_observations(source, conflicts)
    as_of = pd.Timestamp(as_of_date).normalize()
    clean["_date_key"] = clean.Arrival_Date
    selection_rows, forecast_rows, pair_rows = [], [], []
    coverage_lookup = coverage.set_index(["market_exact", "variety_exact"], drop=False)

    for horizon in (1, 7):
        qualified = qualification[horizon]
        eligible = qualified.loc[qualified.predictive_experiment_eligible.astype(str).str.casefold().isin({"true", "1"})]
        for item in eligible.sort_values(["market_exact", "variety_exact"], kind="stable").to_dict("records"):
            market, variety = str(item["market_exact"]), str(item["variety_exact"])
            series = clean.loc[clean.Market.astype(str).eq(market) & clean.Variety.astype(str).eq(variety)].copy()
            pairs = exact_target_pairs(series, horizon)
            split_labels, split_details = assign_series_splits(pairs, horizon) if len(pairs) else (pd.Series(dtype=str), {})
            pairs["split"] = split_labels.to_numpy() if len(pairs) else []
            pairs["target_source_gap_days"] = pairs.Arrival_Date.map(
                series.set_index("Arrival_Date").index.to_series().diff().dt.days
            ) if len(pairs) else pd.Series(dtype=float)
            latest = series.Arrival_Date.max() if len(series) else pd.NaT
            days_since = int((as_of - latest).days) if pd.notna(latest) else None
            cov = coverage_lookup.loc[(market, variety)]
            if isinstance(cov, pd.DataFrame):
                cov = cov.iloc[0]
            gap = int(cov.largest_gap_days_between_observations)
            train_n = int((pairs.split == "train").sum()) if len(pairs) else 0
            valid_n = int((pairs.split == "validation").sum()) if len(pairs) else 0
            test_n = int((pairs.split == "test").sum()) if len(pairs) else 0
            reasons = []
            if days_since is None or days_since > max_age_days:
                reasons.append(f"stale latest observation ({days_since} days; maximum {max_age_days})")
            if gap > max_gap_days:
                reasons.append(f"largest reporting gap {gap} days exceeds {max_gap_days}")
            if train_n < 30 or valid_n < 30:
                reasons.append("post-embargo training/validation split below 30 rows")
            if test_n < min_test_rows:
                reasons.append(f"post-embargo test rows {test_n} below {min_test_rows}")
            selected = not reasons
            selection_rows.append({
                "horizon_days": horizon, "market_exact": market, "variety_exact": variety,
                "first_observation_date": series.Arrival_Date.min().date().isoformat() if len(series) else "",
                "last_observation_date": latest.date().isoformat() if pd.notna(latest) else "",
                "conflict_free_observations": len(series), "days_since_last_observation": days_since,
                "largest_reporting_gap_days": gap,
                "median_reporting_interval_days": float(cov.median_interval_days),
                "exact_target_date_pairs": len(pairs),
                "training_rows_after_embargo": train_n,
                "validation_rows_after_embargo": valid_n,
                "test_rows_after_embargo": test_n,
                "qualification_eligible": True,
                "selected_for_experiment": selected,
                "eligibility_and_selection_reasons": (
                    "selected: passed qualification, freshness, gap, and test-count criteria"
                    if selected else "excluded from experiment: " + "; ".join(reasons)
                ),
                "split_embargo_valid": bool(
                    split_details and
                    (pd.isna(split_details["validation_boundary"]) or train_n == 0 or split_details["train_target_max"] < split_details["validation_boundary"]) and
                    (pd.isna(split_details["test_boundary"]) or valid_n == 0 or split_details["validation_target_max"] < split_details["test_boundary"])
                ),
            })
            if not selected:
                continue
            allowed_splits = {"train", "validation", "test", "purged_train", "purged_validation"}
            if not len(pairs) or not set(pairs.split).issubset(allowed_splits):
                raise ValueError(f"Unassigned pair in {market}/{variety}/{horizon}d split")
            train = pairs.loc[pairs.split.eq("train")]
            if train.empty:
                raise ValueError(f"No training rows for {market}/{variety}/{horizon}d historical baseline")
            train_median = float(train.origin_modal_price.median())
            # The robust change threshold is computed from training data only.
            train_changes = train.origin_modal_price.diff().abs().dropna()
            high_change_threshold = float(train_changes.quantile(0.90)) if len(train_changes) else 0.0
            test_pairs = pairs.loc[pairs.split.eq("test")].copy()
            for row in test_pairs.itertuples(index=False):
                shared = {
                    "horizon_days": horizon, "market_exact": market, "variety_exact": variety,
                    "origin_date": row.Arrival_Date.date().isoformat(),
                    "target_date": row.target_date.date().isoformat(),
                    "origin_price": float(row.origin_modal_price), "actual_price": float(row.target_modal_price),
                    "reporting_interval_before_origin_days": int(row.target_source_gap_days) if pd.notna(row.target_source_gap_days) else 0,
                    "absolute_price_change_from_origin": float(abs(row.target_modal_price - row.origin_modal_price)),
                    "absolute_percent_change_from_origin": float(abs((row.target_modal_price - row.origin_modal_price) / row.origin_modal_price * 100)) if row.origin_modal_price else np.nan,
                    "training_only_p90_abs_observation_change": high_change_threshold,
                }
                shared["large_change_vs_training_threshold"] = shared["absolute_price_change_from_origin"] > high_change_threshold
                pair_rows.append(shared)
                forecast_rows.extend([
                    {**shared, "method": "persistence", "forecast_price": float(row.origin_modal_price),
                     "historical_baseline_train_median": train_median},
                    {**shared, "method": "training_median", "forecast_price": train_median,
                     "historical_baseline_train_median": train_median},
                ])

    selection = pd.DataFrame(selection_rows).sort_values(["horizon_days", "market_exact", "variety_exact"], kind="stable").reset_index(drop=True)
    forecasts = pd.DataFrame(forecast_rows)
    if not forecasts.empty:
        forecasts["signed_error_inr_per_quintal"] = forecasts.forecast_price - forecasts.actual_price
        forecasts["absolute_error_inr_per_quintal"] = forecasts.signed_error_inr_per_quintal.abs()
        forecasts["absolute_percent_error"] = np.where(
            forecasts.actual_price.abs().gt(0),
            forecasts.absolute_error_inr_per_quintal / forecasts.actual_price.abs() * 100,
            np.nan,
        )
    pairs_out = pd.DataFrame(pair_rows).drop_duplicates(["horizon_days", "market_exact", "variety_exact", "origin_date", "target_date"])
    return selection, forecasts, pairs_out, clean


def aggregate_metrics(forecasts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if forecasts.empty:
        empty = pd.DataFrame()
        return empty, empty, empty
    per_series = pd.DataFrame([
        _metric_record(group, {"horizon_days": int(h), "market_exact": market, "variety_exact": variety, "method": method})
        for (h, market, variety, method), group in forecasts.groupby(["horizon_days", "market_exact", "variety_exact", "method"], sort=True)
    ])
    pooled = pd.DataFrame([
        _metric_record(group, {"horizon_days": int(h), "method": method, "aggregation": "pooled_test_forecasts"})
        for (h, method), group in forecasts.groupby(["horizon_days", "method"], sort=True)
    ])
    macro_rows = []
    for (horizon, method), group in per_series.groupby(["horizon_days", "method"], sort=True):
        macro_rows.append({
            "horizon_days": int(horizon), "method": method, "aggregation": "unweighted_mean_of_series_metrics",
            "series_count": int(len(group)),
            "evaluated_forecasts": int(group.evaluated_forecasts.sum()),
            "mae_inr_per_quintal": float(group.mae_inr_per_quintal.mean()),
            "rmse_inr_per_quintal": float(group.rmse_inr_per_quintal.mean()),
            "mape_percent": float(group.mape_percent.mean()),
            "mape_limitation": "unweighted series mean; percentage errors unstable near zero",
        })
    return per_series, pooled, pd.DataFrame(macro_rows)


def build_error_analysis(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Report per-forecast errors and summary by prior reporting interval and price move."""
    if forecasts.empty:
        return pd.DataFrame()
    data = forecasts.copy()
    data["signed_error"] = data.forecast_price - data.actual_price
    data["absolute_error"] = data.signed_error.abs()
    data["squared_error"] = data.signed_error.pow(2)
    data["reporting_interval_band"] = pd.cut(
        data.reporting_interval_before_origin_days,
        bins=[-1, 2, 13, 89, np.inf], labels=["1-2 days", "3-13 days", "14-89 days", "90+ days"],
    ).astype(str)
    summary = data.groupby(["horizon_days", "market_exact", "variety_exact", "method", "reporting_interval_band", "large_change_vs_training_threshold"], observed=True).agg(
        forecasts=("absolute_error", "size"), mean_absolute_error=("absolute_error", "mean"),
        median_absolute_error=("absolute_error", "median"), mean_absolute_price_change=("absolute_price_change_from_origin", "mean"),
        mean_reporting_interval_days=("reporting_interval_before_origin_days", "mean"),
    ).reset_index()
    summary["analysis_scope"] = "descriptive test-set error breakdown; no causal interpretation"
    return summary


def largest_forecast_errors(forecasts: pd.DataFrame, limit_per_series_method: int = 20) -> pd.DataFrame:
    if forecasts.empty:
        return pd.DataFrame()
    data = forecasts.copy()
    data["signed_error_inr_per_quintal"] = data.forecast_price - data.actual_price
    data["absolute_error_inr_per_quintal"] = data.signed_error_inr_per_quintal.abs()
    data["absolute_percent_error"] = np.where(
        data.actual_price.abs().gt(0), data.absolute_error_inr_per_quintal / data.actual_price.abs() * 100, np.nan,
    )
    return (
        data.sort_values(
            ["horizon_days", "market_exact", "variety_exact", "method", "absolute_error_inr_per_quintal"],
            ascending=[True, True, True, True, False], kind="stable",
        )
        .groupby(["horizon_days", "market_exact", "variety_exact", "method"], sort=True, group_keys=False)
        .head(limit_per_series_method).reset_index(drop=True)
    )


def run_experiments(
    pilot_dir: Path = PILOT_DIR, output_dir: Path = EXPERIMENT_DIR,
    *, as_of_date: str | None = None, max_age_days: int = DEFAULT_MAX_AGE_DAYS,
    max_gap_days: int = DEFAULT_MAX_GAP_DAYS, min_test_rows: int = MIN_TEST_ROWS,
) -> dict[str, Any]:
    pilot_dir, output_dir = Path(pilot_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_day = as_of_date or date.today().isoformat()
    source_path = pilot_dir / "historical_observations.csv"
    conflict_path = pilot_dir / "conflicting_observations.csv"
    coverage_path = pilot_dir / "series_level_coverage.csv"
    qualification_paths = {1: pilot_dir / "horizon_1_day_readiness.csv", 7: pilot_dir / "horizon_7_day_readiness.csv"}
    source = pd.read_csv(source_path, dtype=str, keep_default_na=False)
    conflicts = pd.read_csv(conflict_path, dtype=str, keep_default_na=False)
    coverage = pd.read_csv(coverage_path)
    qualification = {h: pd.read_csv(path) for h, path in qualification_paths.items()}
    selection, forecasts, pairs, clean = select_and_evaluate(
        source, conflicts, coverage, qualification, as_of_date=run_day,
        max_age_days=max_age_days, max_gap_days=max_gap_days, min_test_rows=min_test_rows,
    )
    per_series, pooled, macro = aggregate_metrics(forecasts)
    error_analysis = build_error_analysis(forecasts)
    largest_errors = largest_forecast_errors(forecasts)
    outputs = {
        "series_selection.csv": selection,
        "forecast_level_results.csv": forecasts,
        "paired_test_dates.csv": pairs,
        "per_series_metrics.csv": per_series,
        "aggregate_metrics.csv": pooled,
        "macro_average_metrics.csv": macro,
        "error_analysis.csv": error_analysis,
        "largest_forecast_errors.csv": largest_errors,
    }
    for name, frame in outputs.items():
        _write_csv(frame, output_dir / name)
    selected_counts = {
        str(h): int(selection.loc[selection.horizon_days.eq(h), "selected_for_experiment"].sum())
        for h in (1, 7)
    }
    candidate_counts = {}
    for horizon in (1, 7):
        eligible_mask = qualification[horizon]["predictive_experiment_eligible"].astype(str).str.casefold().isin({"true", "1"})
        candidate_counts[str(horizon)] = int(eligible_mask.sum())
    summary = {
        "analysis_date": run_day,
        "district": "Hooghly", "crop": "Onion",
        "source_observations": int(len(source)), "conflict_free_valid_observations": int(len(clean)),
        "eligibility_candidates_reviewed": candidate_counts,
        "selected_series_by_horizon": selected_counts,
        "selected_series": {
            str(h): selection.loc[selection.horizon_days.eq(h) & selection.selected_for_experiment, ["market_exact", "variety_exact"]].to_dict("records")
            for h in (1, 7)
        },
        "out_of_sample_forecasts_by_horizon": {
            str(h): int(forecasts.loc[forecasts.horizon_days.eq(h) & forecasts.method.eq("persistence")].shape[0])
            for h in (1, 7)
        },
        "methods": ["persistence", "training_median"],
        "evaluation_partition": "test only; identical origin and target dates for all methods within exact series and horizon",
        "selection_policy": {
            "max_days_since_latest_observation": max_age_days,
            "max_largest_historical_gap_days": max_gap_days,
            "min_post_embargo_test_rows": min_test_rows,
            "eligibility_source": "Phase 4.8 one-day/seven-day qualification report; exact target matches and 70/15/15 chronological splits with horizon embargo",
            "selection_uses_test_performance": False,
        },
        "weather_or_arrivals_used": False,
        "production_integration": False,
        "limitations": [
            "A series/horizon screen is not evidence of stable future forecast performance.",
            "Evaluation dates are sparse market observations with exact calendar targets; no prices are imputed.",
            "MAPE is unstable near zero and omitted for zero-valued actuals.",
            "Pooled metrics can be dominated by series with more test dates; macro averages are also reported.",
            "Error patterns are descriptive and do not establish causal effects of gaps or price moves.",
        ],
    }
    _write_json(summary, output_dir / "experiment_summary.json")
    config = {
        "analysis_date": run_day, "horizons_days": [1, 7],
        "series_key": ["Market", "Variety"], "conflict_policy": "exclude all variants at conflicted date/market/variety keys",
        "target_policy": "exact observation at source date plus horizon calendar days; no interpolation or filling",
        "split": "chronological 70/15/15 of unique paired source/origin dates; purge train/validation pairs whose targets reach next partition",
        "phase_4_8_qualification_minimums": {
            "train_rows": 30, "validation_rows": 30, "test_rows": 30,
            "target_months": 10, "target_years": 2,
        },
        "scoring_partition": "test only", "baselines": {
            "persistence": "origin-day observed modal price",
            "training_median": "median of conflict-free source prices from training-pair origins only; frozen for validation/test",
        },
        "selection_thresholds": summary["selection_policy"],
        "metrics": ["MAE", "RMSE", "MAPE"], "mape_note": "computed only for nonzero actual prices",
        "xgboost_evaluated": False, "weather_and_arrivals_used": False,
    }
    _write_json(config, output_dir / "experiment_config.json")
    _write_markdown(output_dir, summary, per_series, pooled, macro, selection)
    input_paths = [source_path, conflict_path, coverage_path, *qualification_paths.values()]
    all_paths = sorted(p for p in output_dir.rglob("*") if p.is_file() and p.name != "reproducibility_manifest.json")
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_sha256": {str(path.relative_to(pilot_dir)): _sha256(path) for path in input_paths},
        "output_sha256": {str(path.relative_to(output_dir)): _sha256(path) for path in all_paths},
        "secrets_included": False, "production_artifacts_read_or_written": False,
    }
    _write_json(manifest, output_dir / "reproducibility_manifest.json")
    return summary


def _write_markdown(
    output_dir: Path, summary: dict[str, Any], per_series: pd.DataFrame,
    pooled: pd.DataFrame, macro: pd.DataFrame, selection: pd.DataFrame,
) -> None:
    lines = [
        "# Hooghly–Onion controlled baseline experiments", "",
        f"Analysis date: {summary['analysis_date']}. This is an isolated research experiment; no production integration was made.", "",
        "## Selection", "",
        "The review starts with each Phase 4.8 horizon-eligible series. A series is selected independently for a horizon only when its latest observation is at most 30 days old, its largest historical reporting gap is at most 60 days, and its post-embargo test set has at least 30 exact target pairs. Phase 4.8 already requires at least 30 rows in train, validation, and test, 10 target months, and 2 target years. No test score is used for selection.", "",
        f"Reviewed {summary['eligibility_candidates_reviewed']['1']} one-day and {summary['eligibility_candidates_reviewed']['7']} seven-day candidates. Selected {summary['selected_series_by_horizon']['1']} for one day and {summary['selected_series_by_horizon']['7']} for seven days.", "",
        "See `series_selection.csv` for all candidate dates, conflict-free counts, recency, gaps, exact pair counts, split availability, and each inclusion/exclusion reason.", "",
        "## Experiment design", "",
        "Only exact market/variety series and conflict-free observations are used. Targets require an observation exactly one or seven calendar days after the origin. The shared chronological 70/15/15 split is applied to exact target pairs and horizon-crossing train/validation pairs are purged. Metrics use the test partition only.", "",
        "Persistence predicts the observed modal price at the origin. The simple historical baseline predicts a median calculated only from training-pair origin prices, frozen through validation and test. Both methods use the same test origin and target dates. No missing target prices are filled.", "",
        "## Test metrics", "",
        "`per_series_metrics.csv` reports each series/horizon/method; `aggregate_metrics.csv` reports pooled test forecasts and `macro_average_metrics.csv` reports an unweighted average across series. MAPE excludes zero actuals and can be unstable near zero. MAE/RMSE are in INR per quintal.", "",
    ]
    for horizon in (1, 7):
        lines.extend([f"### {horizon}-day horizon", ""])
        rows = pooled.loc[pooled.horizon_days.eq(horizon)] if not pooled.empty else pooled
        if rows.empty:
            lines.append("No selected series produced test forecasts.")
        else:
            for row in rows.to_dict("records"):
                lines.append(f"- {row['method']}: n={row['evaluated_forecasts']}, MAE={row['mae_inr_per_quintal']:.2f}, RMSE={row['rmse_inr_per_quintal']:.2f}, MAPE={row['mape_percent']:.2f}%.")
        lines.append("")
    lines.extend([
        "## Error analysis and limits", "",
        "`error_analysis.csv` groups test errors by the observed interval before the forecast origin and by whether the origin-to-target price move exceeds a threshold computed from training changes. `forecast_level_results.csv` contains every error; `largest_forecast_errors.csv` ranks the largest absolute errors within each series/horizon/method. These breakdowns are descriptive, not causal.", "",
        "Pooled scores can hide weak series; compare the individual rows and macro averages. The evaluation covers only the selected exact series and its sparse observed target dates, not every calendar day. XGBoost was not run because the requested first comparison is between simple baselines. Weather and arrivals were not used.", "",
        "Rebuild with `./.venv/bin/python -m ml_engine.agriculture.hooghly_onion_baseline_experiments`.",
    ])
    (output_dir / "research_documentation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    summary = run_experiments()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
