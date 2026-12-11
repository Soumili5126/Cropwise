"""Expanding-window, exact-target baseline evaluation for the Hooghly onion pilot."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.agriculture.hooghly_onion_baseline_experiments import (
    PILOT_DIR, _metric_record, _sha256, exact_target_pairs,
    prepare_conflict_free_observations,
)

OUTPUT_DIR = PILOT_DIR / "experiments" / "rolling_origin"
PHASE49_DIR = PILOT_DIR / "experiments"
EXPECTED_SERIES = [
    ("Champadanga APMC", "Nasik"),
    ("Pandua APMC", "Dry F.A.Q."),
    ("Sheoraphuly APMC", "Nasik"),
]
HORIZONS = (1, 7)
WINDOW_START = pd.Timestamp("2026-01-01")
WINDOW_DAYS = 60
MAX_FRESHNESS_DAYS = 30
MIN_TRAINING_PAIRS = 30
MIN_TEST_PAIRS = 10


def _write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")


def define_windows(last_observation_date: str | pd.Timestamp,
                   start: str | pd.Timestamp = WINDOW_START,
                   window_days: int = WINDOW_DAYS) -> pd.DataFrame:
    """Create fixed, non-overlapping target-date windows through the input cutoff."""
    if window_days < 1:
        raise ValueError("window_days must be positive")
    start_date = pd.Timestamp(start).normalize()
    data_end = pd.Timestamp(last_observation_date).normalize() + pd.Timedelta(1, unit="D")
    rows = []
    cursor = start_date
    index = 1
    while cursor < data_end:
        planned_end = cursor + pd.Timedelta(window_days, unit="D")
        end = min(planned_end, data_end)
        rows.append({
            "window_id": f"W{index:02d}", "evaluation_start": cursor.date().isoformat(),
            "evaluation_end_exclusive": end.date().isoformat(),
            "evaluation_end_inclusive": (end - pd.Timedelta(1, unit="D")).date().isoformat(),
            "planned_window_days": window_days,
            "observed_window_days": int((end - cursor).days),
            "partial_window": end < planned_end,
        })
        cursor, index = end, index + 1
    return pd.DataFrame(rows)


def _empty_selection_reason(selection: pd.DataFrame, horizon: int, market: str, variety: str) -> str | None:
    rows = selection.loc[
        selection.horizon_days.eq(horizon)
        & selection.market_exact.eq(market)
        & selection.variety_exact.eq(variety)
    ]
    if rows.empty:
        return "exact series absent from Phase 4.9 selection report"
    if str(rows.iloc[0].selected_for_experiment).casefold() not in {"true", "1"}:
        return "series is not selected for this horizon in the Phase 4.9 report"
    return None


def evaluate_rolling_origins(
    observations: pd.DataFrame,
    conflicts: pd.DataFrame,
    phase49_selection: pd.DataFrame,
    *,
    window_start: str = "2026-01-01",
    window_days: int = 60,
    max_freshness_days: int = MAX_FRESHNESS_DAYS,
    min_training_pairs: int = MIN_TRAINING_PAIRS,
    min_test_pairs: int = MIN_TEST_PAIRS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate both baselines at each exact test origin using only embargo-safe past pairs."""
    clean = prepare_conflict_free_observations(observations, conflicts)
    if clean.empty:
        raise ValueError("No conflict-free, valid input observations")
    cutoff = clean.Arrival_Date.max()
    windows = define_windows(cutoff, window_start, window_days)
    assessment_rows: list[dict[str, Any]] = []
    forecast_rows: list[dict[str, Any]] = []

    for horizon in HORIZONS:
        for market, variety in EXPECTED_SERIES:
            reason = _empty_selection_reason(phase49_selection, horizon, market, variety)
            series = clean.loc[clean.Market.astype(str).eq(market) & clean.Variety.astype(str).eq(variety)].copy()
            if series.empty:
                reason = reason or "no conflict-free observations for exact series"
            pairs = exact_target_pairs(series, horizon) if not series.empty else pd.DataFrame()
            if len(pairs):
                pairs = pairs.sort_values(["Arrival_Date", "target_date"], kind="stable").reset_index(drop=True)

            for window in windows.to_dict("records"):
                start = pd.Timestamp(window["evaluation_start"])
                end = pd.Timestamp(window["evaluation_end_exclusive"])
                prior_observations = series.loc[series.Arrival_Date.le(start), "Arrival_Date"] if len(series) else pd.Series(dtype="datetime64[ns]")
                latest_at_start = prior_observations.max() if len(prior_observations) else pd.NaT
                freshness = int((start - latest_at_start).days) if pd.notna(latest_at_start) else None
                window_pairs = pairs.loc[pairs.target_date.ge(start) & pairs.target_date.lt(end)].copy() if len(pairs) else pd.DataFrame()
                reasons = [reason] if reason else []
                if freshness is None or freshness > max_freshness_days:
                    reasons.append(f"stale at window start ({freshness} days; maximum {max_freshness_days})")
                if len(window_pairs) < min_test_pairs:
                    reasons.append(f"only {len(window_pairs)} exact test pairs; minimum is {min_test_pairs}")

                per_origin: list[tuple[pd.Series, pd.DataFrame]] = []
                for _, test_pair in window_pairs.iterrows():
                    # Horizon embargo: historical labels must end at least one full
                    # forecast horizon before the current origin.
                    train = pairs.loc[pairs.target_date.lt(test_pair.Arrival_Date - pd.Timedelta(horizon, unit="D"))]
                    per_origin.append((test_pair, train))
                train_counts = [len(train) for _, train in per_origin]
                if train_counts and min(train_counts) < min_training_pairs:
                    reasons.append(
                        f"minimum embargo-safe training pairs in window is {min(train_counts)}; minimum is {min_training_pairs}"
                    )
                eligible = not reasons
                assessment_rows.append({
                    **window, "horizon_days": horizon, "market_exact": market, "variety_exact": variety,
                    "training_start": min(
                        (train.Arrival_Date.min().date().isoformat() for _, train in per_origin if len(train)), default=""),
                    "training_end_max_across_origins": max(
                        (train.Arrival_Date.max().date().isoformat() for _, train in per_origin if len(train)), default=""),
                    "minimum_training_pairs": min(train_counts) if train_counts else 0,
                    "maximum_training_pairs": max(train_counts) if train_counts else 0,
                    "training_observations_at_first_origin": train_counts[0] if train_counts else 0,
                    "eligible_test_pairs": len(window_pairs),
                    "first_test_origin": window_pairs.Arrival_Date.min().date().isoformat() if len(window_pairs) else "",
                    "last_test_origin": window_pairs.Arrival_Date.max().date().isoformat() if len(window_pairs) else "",
                    "first_test_target": window_pairs.target_date.min().date().isoformat() if len(window_pairs) else "",
                    "last_test_target": window_pairs.target_date.max().date().isoformat() if len(window_pairs) else "",
                    "latest_observation_at_window_start": latest_at_start.date().isoformat() if pd.notna(latest_at_start) else "",
                    "freshness_days_at_window_start": freshness,
                    "horizon_embargo_days": horizon,
                    "embargo_rule": "training target date < evaluation origin date minus horizon days",
                    "window_status": "eligible" if eligible else "ineligible",
                    "ineligibility_reasons": "; ".join(reasons),
                })
                if not eligible:
                    continue

                for test_pair, train in per_origin:
                    # Assert both no future labels and the full horizon embargo.
                    if not train.empty and not (train.target_date < test_pair.Arrival_Date - pd.Timedelta(horizon, unit="D")).all():
                        raise AssertionError("Horizon embargo violation")
                    if not train.empty and not (train.target_date <= test_pair.Arrival_Date).all():
                        raise AssertionError("Future target entered baseline training")
                    train_median = float(train.origin_modal_price.median())
                    origin_price = float(test_pair.origin_modal_price)
                    actual = float(test_pair.target_modal_price)
                    shared = {
                        "window_id": window["window_id"], "horizon_days": horizon,
                        "market_exact": market, "variety_exact": variety,
                        "origin_date": test_pair.Arrival_Date.date().isoformat(),
                        "target_date": test_pair.target_date.date().isoformat(),
                        "origin_price": origin_price, "actual_price": actual,
                        "training_pair_count": len(train),
                        "training_start": train.Arrival_Date.min().date().isoformat() if len(train) else "",
                        "training_end": train.Arrival_Date.max().date().isoformat() if len(train) else "",
                        "latest_training_target": train.target_date.max().date().isoformat() if len(train) else "",
                        "horizon_embargo_days": horizon,
                        "data_freshness_days_at_origin": int((test_pair.Arrival_Date - series.loc[series.Arrival_Date.le(test_pair.Arrival_Date), "Arrival_Date"].max()).days),
                        "training_median": train_median,
                    }
                    for method, prediction in (("persistence", origin_price), ("training_median", train_median)):
                        err = prediction - actual
                        forecast_rows.append({
                            **shared, "method": method, "forecast_price": prediction,
                            "signed_error_inr_per_quintal": err,
                            "absolute_error_inr_per_quintal": abs(err),
                            "absolute_percent_error": abs(err) / abs(actual) * 100 if actual else np.nan,
                        })

    return pd.DataFrame(assessment_rows), pd.DataFrame(forecast_rows), clean, windows


def metrics_tables(forecasts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if forecasts.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    series_rows, window_rows, aggregate_rows = [], [], []
    group_keys = ["horizon_days", "market_exact", "variety_exact", "method"]
    for key, group in forecasts.groupby(group_keys, sort=True):
        series_rows.append(_metric_record(group, dict(zip(group_keys, key))))
    window_keys = ["window_id", "horizon_days", "market_exact", "variety_exact", "method"]
    for key, group in forecasts.groupby(window_keys, sort=True):
        window_rows.append(_metric_record(group, dict(zip(window_keys, key))))
    for (horizon, method), group in forecasts.groupby(["horizon_days", "method"], sort=True):
        aggregate_rows.append(_metric_record(group, {
            "horizon_days": int(horizon), "method": method, "aggregation": "pooled_all_eligible_test_pairs",
        }))
    return pd.DataFrame(series_rows), pd.DataFrame(window_rows), pd.DataFrame(aggregate_rows)


def horizon_window_metrics(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Pool exact series within each independent window for period-level trend review."""
    if forecasts.empty:
        return pd.DataFrame()
    rows = []
    keys = ["window_id", "horizon_days", "method"]
    for key, group in forecasts.groupby(keys, sort=True):
        rows.append(_metric_record(group, dict(zip(keys, key))))
    return pd.DataFrame(rows)


def stability_tables(window_metrics: pd.DataFrame, series_metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if window_metrics.empty:
        return pd.DataFrame(), pd.DataFrame()
    rows = []
    join = ["window_id", "horizon_days", "market_exact", "variety_exact"]
    for key, group in window_metrics.groupby(join, sort=True):
        scores = group.set_index("method")
        row = dict(zip(join, key))
        if {"persistence", "training_median"}.issubset(scores.index):
            p, m = scores.loc["persistence"], scores.loc["training_median"]
            row.update({
                "persistence_mae": p.mae_inr_per_quintal,
                "training_median_mae": m.mae_inr_per_quintal,
                "persistence_rmse": p.rmse_inr_per_quintal,
                "training_median_rmse": m.rmse_inr_per_quintal,
                "persistence_mape": p.mape_percent,
                "training_median_mape": m.mape_percent,
                "persistence_wins_mae": bool(p.mae_inr_per_quintal < m.mae_inr_per_quintal),
                "persistence_wins_rmse": bool(p.rmse_inr_per_quintal < m.rmse_inr_per_quintal),
                "persistence_wins_mape": bool(p.mape_percent < m.mape_percent),
            })
        rows.append(row)
    stability = pd.DataFrame(rows)
    summary_rows = []
    for (horizon, market, variety), group in stability.groupby(["horizon_days", "market_exact", "variety_exact"], sort=True):
        summary_rows.append({
            "horizon_days": int(horizon), "market_exact": market, "variety_exact": variety,
            "windows_evaluated": int(group.persistence_wins_mae.notna().sum()),
            "persistence_mae_window_wins": int(group.persistence_wins_mae.sum()),
            "persistence_rmse_window_wins": int(group.persistence_wins_rmse.sum()),
            "persistence_mape_window_wins": int(group.persistence_wins_mape.sum()),
            "mae_win_rate": float(group.persistence_wins_mae.mean()),
            "rmse_win_rate": float(group.persistence_wins_rmse.mean()),
            "mape_win_rate": float(group.persistence_wins_mape.mean()),
        })
    return stability, pd.DataFrame(summary_rows)


def run_experiment(pilot_dir: Path = PILOT_DIR, phase49_dir: Path = PHASE49_DIR,
                   output_dir: Path = OUTPUT_DIR, *, window_start: str = "2026-01-01",
                   window_days: int = WINDOW_DAYS) -> dict[str, Any]:
    pilot_dir, phase49_dir, output_dir = Path(pilot_dir), Path(phase49_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "observations": pilot_dir / "historical_observations.csv",
        "conflicts": pilot_dir / "conflicting_observations.csv",
        "selection": phase49_dir / "series_selection.csv",
    }
    source = pd.read_csv(paths["observations"], dtype=str, keep_default_na=False)
    conflicts = pd.read_csv(paths["conflicts"], dtype=str, keep_default_na=False)
    selection = pd.read_csv(paths["selection"], dtype=str, keep_default_na=False)
    selection["horizon_days"] = pd.to_numeric(selection.horizon_days, errors="coerce")
    assessments, forecasts, clean, windows = evaluate_rolling_origins(
        source, conflicts, selection, window_start=window_start, window_days=window_days,
    )
    series_metrics, window_metrics, aggregate = metrics_tables(forecasts)
    horizon_windows = horizon_window_metrics(forecasts)
    stability, stability_summary = stability_tables(window_metrics, series_metrics)
    error_distribution = forecasts.groupby(["horizon_days", "method"], sort=True).absolute_error_inr_per_quintal.agg(
        forecast_count="count", median_absolute_error="median", p90_absolute_error=lambda s: s.quantile(.90),
        p95_absolute_error=lambda s: s.quantile(.95), max_absolute_error="max",
    ).reset_index() if len(forecasts) else pd.DataFrame()
    largest_errors = (
        forecasts.sort_values(
            ["horizon_days", "market_exact", "variety_exact", "method", "absolute_error_inr_per_quintal"],
            ascending=[True, True, True, True, False], kind="stable",
        ).groupby(["horizon_days", "market_exact", "variety_exact", "method"], sort=True, group_keys=False)
        .head(10).reset_index(drop=True)
        if len(forecasts) else pd.DataFrame()
    )
    series_contribution = (
        forecasts.loc[forecasts.method.eq("persistence")]
        .groupby(["horizon_days", "market_exact", "variety_exact"], sort=True).size()
        .rename("forecast_count").reset_index()
    )
    if len(series_contribution):
        series_contribution["horizon_forecast_share"] = series_contribution.forecast_count / series_contribution.groupby("horizon_days").forecast_count.transform("sum")
    files = {
        "window_definitions.csv": windows,
        "window_eligibility.csv": assessments,
        "forecast_level_results.csv": forecasts,
        "per_series_metrics.csv": series_metrics,
        "per_window_metrics.csv": window_metrics,
        "horizon_window_metrics.csv": horizon_windows,
        "aggregate_metrics.csv": aggregate,
        "error_distributions.csv": error_distribution,
        "largest_forecast_errors.csv": largest_errors,
        "series_forecast_contribution.csv": series_contribution,
        "stability_by_window.csv": stability,
        "stability_by_series.csv": stability_summary,
    }
    for name, frame in files.items():
        frame.to_csv(output_dir / name, index=False)
    eligible = assessments.loc[assessments.window_status.eq("eligible")]
    wins = stability_summary.groupby("horizon_days").agg(
        series_count=("market_exact", "size"), mean_window_mae_win_rate=("mae_win_rate", "mean"),
        mean_window_rmse_win_rate=("rmse_win_rate", "mean"), mean_window_mape_win_rate=("mape_win_rate", "mean"),
    ).reset_index() if not stability_summary.empty else pd.DataFrame()
    summary = {
        "district": "Hooghly", "crop": "Onion", "analysis_date": pd.Timestamp.now(tz="Asia/Kolkata").date().isoformat(),
        "fixed_series_from_phase_4_9": [{"market": m, "variety": v} for m, v in EXPECTED_SERIES],
        "horizons_days": list(HORIZONS), "window_count": int(len(windows)),
        "eligible_series_windows": int(len(eligible)),
        "ineligible_series_windows": int(len(assessments) - len(eligible)),
        "ineligible_window_reasons": assessments.loc[assessments.window_status.eq("ineligible"),
            ["window_id", "horizon_days", "market_exact", "variety_exact", "ineligibility_reasons"]].to_dict("records"),
        "forecast_counts_by_horizon": {
            str(h): int(forecasts.loc[forecasts.horizon_days.eq(h) & forecasts.method.eq("persistence")].shape[0])
            for h in HORIZONS
        },
        "persistence_win_rates_by_horizon": wins.to_dict("records"),
        "methods": ["persistence", "training_median"], "production_integration": False,
        "weather_or_arrivals_used": False,
        "window_policy": "non-overlapping fixed 60-calendar-day target windows beginning 2026-01-01; final window truncated at latest input date",
        "training_policy": "expanding exact-target training pairs; per-origin train target must be earlier than origin minus forecast horizon",
        "limitations": [
            "Rolling windows overlap in their expanding training histories; only test windows are non-overlapping.",
            "Prices are evaluated only when exact calendar-day target observations exist; missing dates are not filled.",
            "The selected series have roughly one year of recent data and do not span many seasonal cycles.",
            "MAPE may be unstable near zero; error breakdowns are descriptive and not causal.",
        ],
    }
    _write_json(summary, output_dir / "experiment_summary.json")
    config = {
        "source_files": {k: str(v.relative_to(pilot_dir if k != "selection" else phase49_dir)) for k, v in paths.items()},
        "series_selection_source": "Phase 4.9 series_selection.csv; fixed exact labels",
        "series": summary["fixed_series_from_phase_4_9"], "horizons_days": list(HORIZONS),
        "window_start": window_start, "window_days": window_days, "max_freshness_days_at_window_start": MAX_FRESHNESS_DAYS,
        "min_training_pairs_per_origin": MIN_TRAINING_PAIRS, "min_test_pairs_per_window": MIN_TEST_PAIRS,
        "test_window_definition": "target_date in [window_start, window_end_exclusive); windows are non-overlapping",
        "target_matching": "exact observed source date plus horizon calendar days; no interpolation/fill",
        "conflicts": "exclude every exact date/market/variety conflict key per Phase 4.8 manifest",
        "horizon_embargo": "training target date < current evaluation origin date minus horizon days",
        "persistence": "modal price observed at exact test origin",
        "training_median": "median of eligible historical training-pair origin modal prices; recalculated at every origin",
        "metric_partition": "eligible test pairs only; identical dates for both methods",
        "weather_or_arrivals_used": False, "complex_models_used": False,
    }
    _write_json(config, output_dir / "experiment_config.json")
    _write_documents(output_dir, summary, aggregate, stability_summary, assessments, horizon_windows)
    all_outputs = sorted(p for p in output_dir.iterdir() if p.is_file() and p.name != "reproducibility_manifest.json")
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_sha256": {str(path): _sha256(path) for path in paths.values()},
        "output_sha256": {p.name: _sha256(p) for p in all_outputs},
        "secrets_included": False, "production_artifacts_read_or_written": False,
    }
    _write_json(manifest, output_dir / "reproducibility_manifest.json")
    return summary


def _write_documents(output_dir: Path, summary: dict[str, Any], aggregate: pd.DataFrame,
                     stability: pd.DataFrame, assessments: pd.DataFrame,
                     horizon_windows: pd.DataFrame) -> None:
    lines = [
        "# Hooghly–Onion rolling-origin baseline evaluation", "",
        f"Analysis date: {summary['analysis_date']}. Research only; no production integration.", "",
        "## Design", "",
        "Series labels are fixed from the Phase 4.9 selected-series report. Target-date windows are non-overlapping 60-day calendar blocks beginning 2026-01-01; the last block is truncated at the input cutoff. The training history expands after each forecast origin.", "",
        "Targets require an exact observation at origin plus one or seven calendar days. Conflicted date/market/variety keys are excluded. For each forecast, training pairs are restricted to labels ending earlier than the evaluation origin minus the horizon, which provides the horizon embargo. Persistence uses the modal price at the exact origin. The median baseline is recalculated from eligible historical training-pair origin prices only.", "",
        "A window is reported as ineligible if its freshness, exact pair count, or minimum embargo-safe training count fails the configured rule. See `window_eligibility.csv` for every series/horizon/window, including skipped windows and reasons.", "",
        "## Aggregate scores", "",
    ]
    for row in aggregate.to_dict("records"):
        lines.append(f"- {row['horizon_days']}-day {row['method']}: n={row['evaluated_forecasts']}, MAE={row['mae_inr_per_quintal']:.2f}, RMSE={row['rmse_inr_per_quintal']:.2f}, MAPE={row['mape_percent']:.2f}%.")
    lines.extend(["", "## Stability", "", "`stability_by_window.csv` compares methods per non-overlapping test window and exact series. `stability_by_series.csv` summarizes the fraction of evaluated windows in which persistence has lower error. Aggregate wins do not imply wins in each window or series.", ""])
    if not stability.empty:
        for row in stability.to_dict("records"):
            lines.append(f"- {row['horizon_days']}-day {row['market_exact']} / {row['variety_exact']}: persistence wins MAE in {row['persistence_mae_window_wins']}/{row['windows_evaluated']} windows.")
    lines.extend(["", "### Period changes", ""])
    if not horizon_windows.empty:
        for horizon, group in horizon_windows.loc[horizon_windows.method.eq("persistence")].groupby("horizon_days", sort=True):
            first, last = group.iloc[0], group.iloc[-1]
            lines.append(
                f"- {horizon}-day persistence pooled MAE was {first.mae_inr_per_quintal:.2f} in {first.window_id} "
                f"and {last.mae_inr_per_quintal:.2f} in {last.window_id}; window-level scores are in `horizon_window_metrics.csv`."
            )
    lines.extend(["", "## Limits", "", "MAPE can be unstable near zero. Only observed target dates are scored; no missing price is imputed. Error distributions and large errors describe the test data and do not establish causes. Recent histories cover roughly one year, limiting seasonal generalization. No weather, arrivals, or complex models are used.", ""])
    (output_dir / "research_documentation.md").write_text("\n".join(lines), encoding="utf-8")
    report = ["# Rolling-origin stability report", ""]
    report.append(f"Eligible windows: {summary['eligible_series_windows']}; ineligible series-windows: {summary['ineligible_series_windows']}.")
    report.append("")
    report.append("Persistence wins are counted independently by window and series. Review per-window metrics before interpreting pooled aggregates.")
    report.append("")
    if stability.empty:
        report.append("No eligible windows produced forecast metrics.")
    else:
        for horizon, group in stability.groupby("horizon_days", sort=True):
            total = int(group.windows_evaluated.sum())
            wins = int(group.persistence_mae_window_wins.sum())
            report.append(f"- {horizon}-day: persistence lower MAE in {wins}/{total} series-windows.")
    if not horizon_windows.empty:
        report.extend(["", "## Window-level persistence MAE", ""])
        for horizon, group in horizon_windows.loc[horizon_windows.method.eq("persistence")].groupby("horizon_days", sort=True):
            scores = ", ".join(f"{r.window_id}={r.mae_inr_per_quintal:.2f}" for r in group.itertuples())
            report.append(f"- {horizon}-day, pooled across exact series: {scores}.")
    if summary["ineligible_window_reasons"]:
        report.extend(["", "## Ineligible windows", ""])
        for item in summary["ineligible_window_reasons"]:
            report.append(f"- {item['window_id']} {item['horizon_days']}d {item['market_exact']} / {item['variety_exact']}: {item['ineligibility_reasons']}")
    report.extend(["", "The results are a research screen, not evidence of production readiness."])
    (output_dir / "stability_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main() -> int:
    print(json.dumps(run_experiment(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
