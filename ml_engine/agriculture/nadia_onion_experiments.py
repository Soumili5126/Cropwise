"""Isolated, reproducible walk-forward forecasts for qualified Nadia onion series."""
from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ml_engine.agriculture.district_market_pilot import PILOT_DIR
from ml_engine.evaluation.apmc_split_strategy_audit import assign_series_splits

OUTPUT_DIR = PILOT_DIR / "experiments"
HORIZONS = (1, 7)
WINDOWS = 3
MIN_TRAIN = 50
MIN_WINDOW_EVAL = 5
MODEL_PARAMETERS = {"n_estimators": 180, "max_depth": 3, "learning_rate": 0.04, "objective": "reg:squarederror", "eval_metric": "rmse", "tree_method": "hist", "random_state": 42, "n_jobs": 1}
FEATURES = ["current_price", "previous_price_1", "previous_price_2", "previous_price_3", "mean_last_3_observations", "mean_last_7_observations", "volatility_last_7_observations", "price_change_1_observation", "calendar_days_since_previous", "issue_weekday_sin", "issue_weekday_cos", "target_month_sin", "target_month_cos"]


class ExperimentError(RuntimeError):
    """Raised when research data cannot be evaluated without violating controls."""


def prepare_exact_series(frame: pd.DataFrame, market: str, variety: str, horizon: int) -> pd.DataFrame:
    """Filter exact labels, exclude all conflicting keys, and build exact-date pairs."""
    if horizon not in HORIZONS:
        raise ValueError("horizon must be 1 or 7")
    data = frame.copy()
    required = {"Arrival_Date", "Market", "Variety", "Modal_Price", "Min_Price", "Max_Price"}
    if missing := sorted(required - set(data.columns)):
        raise ValueError(f"Missing source columns: {', '.join(missing)}")
    data["Arrival_Date"] = pd.to_datetime(data["Arrival_Date"], dayfirst=True, errors="coerce").dt.normalize()
    for column in ("Modal_Price", "Min_Price", "Max_Price"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.loc[data.Market.astype(str).eq(str(market)) & data.Variety.astype(str).eq(str(variety))].dropna(subset=["Arrival_Date"])
    # After exact API deduplication, >1 unique source row at this key is a conflict.
    counts = data.groupby("Arrival_Date", dropna=False).size()
    conflict_dates = set(counts[counts > 1].index)
    data = data.loc[~data.Arrival_Date.isin(conflict_dates)].copy()
    data = data.loc[data.Modal_Price.gt(0) & data.Min_Price.le(data.Modal_Price) & data.Modal_Price.le(data.Max_Price)]
    data = data.sort_values("Arrival_Date", kind="stable").drop_duplicates("Arrival_Date", keep=False).reset_index(drop=True)
    if data.empty:
        return data.assign(target_date=pd.NaT, target_price=np.nan)

    data["current_price"] = data.Modal_Price.astype(float)
    for lag in (1, 2, 3):
        data[f"previous_price_{lag}"] = data.Modal_Price.shift(lag)
    data["mean_last_3_observations"] = data.Modal_Price.rolling(3, min_periods=1).mean()
    data["mean_last_7_observations"] = data.Modal_Price.rolling(7, min_periods=1).mean()
    data["volatility_last_7_observations"] = data.Modal_Price.rolling(7, min_periods=2).std(ddof=0)
    data["price_change_1_observation"] = data.Modal_Price.diff()
    data["calendar_days_since_previous"] = data.Arrival_Date.diff().dt.days
    data["issue_weekday_sin"] = np.sin(2 * np.pi * data.Arrival_Date.dt.dayofweek / 7)
    data["issue_weekday_cos"] = np.cos(2 * np.pi * data.Arrival_Date.dt.dayofweek / 7)
    target = data[["Arrival_Date", "Modal_Price"]].copy()
    target["target_date"] = target.Arrival_Date + pd.Timedelta(horizon, unit="D")
    target_lookup = target.set_index("Arrival_Date").Modal_Price
    data["target_date"] = data.Arrival_Date + pd.Timedelta(horizon, unit="D")
    data["target_price"] = data.target_date.map(target_lookup)
    data["target_month_sin"] = np.sin(2 * np.pi * data.target_date.dt.month / 12)
    data["target_month_cos"] = np.cos(2 * np.pi * data.target_date.dt.month / 12)
    return data.dropna(subset=["target_price"]).reset_index(drop=True)


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if not len(actual) or actual.shape != predicted.shape or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("metrics require matching non-empty finite arrays")
    error = predicted - actual
    nonzero = actual != 0
    return {"observations": int(len(actual)), "MAE": float(np.mean(np.abs(error))), "RMSE": float(np.sqrt(np.mean(error ** 2))), "MAPE_percent": float(np.mean(np.abs(error[nonzero] / actual[nonzero])) * 100) if nonzero.any() else float("nan"), "Mean_Signed_Error": float(error.mean()), "overprediction_count": int((error > 0).sum()), "underprediction_count": int((error < 0).sum()), "exact_prediction_count": int((error == 0).sum()), "mape_denominator_excluded_zero_count": int((~nonzero).sum())}


def _model_factory():
    try:
        from ml_engine.models.train_models import _xgb_factory
        return _xgb_factory()
    except Exception as exc:
        raise ExperimentError(f"Could not load the existing XGBoost implementation: {exc}") from exc


def _predict(model: Any, train: pd.DataFrame, evaluation: pd.DataFrame, factory: Callable[..., Any]) -> np.ndarray:
    if len(train) < MIN_TRAIN:
        raise ExperimentError(f"Only {len(train)} training pairs; minimum is {MIN_TRAIN}.")
    x_train = train[FEATURES].replace([np.inf, -np.inf], np.nan)
    x_eval = evaluation[FEATURES].replace([np.inf, -np.inf], np.nan)
    medians = x_train.median().fillna(0)
    model.fit(x_train.fillna(medians), train.target_price.astype(float).to_numpy(), verbose=False)
    prediction = np.asarray(model.predict(x_eval.fillna(medians)), dtype=float)
    if prediction.shape != (len(evaluation),) or not np.isfinite(prediction).all():
        raise ExperimentError("Model returned invalid forecasts")
    return prediction


def evaluate_series(data: pd.DataFrame, horizon: int, *, model_factory: Callable[..., Any] | None = None) -> dict[str, Any]:
    """Score the qualification test partition in three expanding walk-forward windows."""
    if len(data) < 1:
        return {"status": "insufficient_data", "reason": "No conflict-free exact target pairs"}
    labels, split = assign_series_splits(data, horizon)
    if not split["same_date_single_split"]:
        raise ExperimentError("Same source dates split across partitions")
    test = data.loc[labels.eq("test")].sort_values("Arrival_Date").reset_index(drop=True)
    if len(test) < WINDOWS * MIN_WINDOW_EVAL:
        return {"status": "insufficient_data", "reason": f"Test pool has {len(test)} pairs; needs at least {WINDOWS * MIN_WINDOW_EVAL}"}
    if not (pd.isna(split["train_target_max"]) or split["train_target_max"] < split["validation_boundary"]):
        raise ExperimentError("Qualification split train horizon embargo failed")
    if not (pd.isna(split["validation_target_max"]) or split["validation_target_max"] < split["test_boundary"]):
        raise ExperimentError("Qualification split validation horizon embargo failed")
    blocks = [indices for indices in np.array_split(np.arange(len(test)), WINDOWS) if len(indices)]
    if len(blocks) != WINDOWS or any(len(block) < MIN_WINDOW_EVAL for block in blocks):
        return {"status": "insufficient_data", "reason": "Walk-forward windows fall below the minimum evaluation size"}
    factory = model_factory or _model_factory()
    predictions, windows = [], []
    prior_training = data.loc[labels.isin(["train", "validation"])].copy()
    for number, block in enumerate(blocks, 1):
        evaluation = test.iloc[block].copy().reset_index(drop=True)
        eval_start = evaluation.Arrival_Date.min()
        train = data.loc[(data.Arrival_Date < eval_start) & (data.target_date < eval_start)].copy()
        # The qualification's earlier eligible target rows can be added only once their labels predate this fold.
        if len(train) < MIN_TRAIN:
            return {"status": "insufficient_data", "reason": f"Walk-forward window {number} has {len(train)} purged training pairs"}
        target_max = train.target_date.max()
        if not target_max < eval_start:
            raise ExperimentError(f"Window {number} violates horizon embargo")
        model = factory(**MODEL_PARAMETERS)
        xgb = _predict(model, train, evaluation, factory)
        base = evaluation.current_price.astype(float).to_numpy()
        actual = evaluation.target_price.astype(float).to_numpy()
        predictions.append(pd.DataFrame({"window": number, "issue_date": evaluation.Arrival_Date.dt.strftime("%Y-%m-%d"), "target_date": evaluation.target_date.dt.strftime("%Y-%m-%d"), "actual_price": actual, "persistence_prediction": base, "xgboost_prediction": xgb, "source_gap_days": evaluation.calendar_days_since_previous, "actual_price_change": actual-base, "market": evaluation.Market.iloc[0], "variety": evaluation.Variety.iloc[0], "district": "Nadia", "crop": "Onion", "horizon_days": horizon}))
        for name, prediction in (("persistence", base), ("xgboost", xgb)):
            metrics = calculate_metrics(actual, prediction)
            windows.append({"window": number, "model": name, "training_pairs": len(train), "training_start": train.Arrival_Date.min().date().isoformat(), "training_end": train.Arrival_Date.max().date().isoformat(), "training_latest_target": target_max.date().isoformat(), "evaluation_rows": len(evaluation), "evaluation_start": eval_start.date().isoformat(), "evaluation_end": evaluation.Arrival_Date.max().date().isoformat(), "horizon_days": horizon, "embargo_verified": True, **metrics})
    predictions = pd.concat(predictions, ignore_index=True)
    if predictions.issue_date.duplicated().any() or predictions.target_date.duplicated().any():
        raise ExperimentError("Walk-forward windows contain duplicate issue or target dates")
    scores = {}
    for name, col in (("persistence", "persistence_prediction"), ("xgboost", "xgboost_prediction")):
        scores[name] = calculate_metrics(predictions.actual_price.to_numpy(), predictions[col].to_numpy())
    return {"status": "evaluated", "split_counts": {part: int(labels.eq(part).sum()) for part in ("train", "validation", "test")}, "split_boundaries": {"validation": str(split["validation_boundary"].date()), "test": str(split["test_boundary"].date())}, "walk_forward_windows": windows, "predictions": predictions, "aggregate_metrics_same_dates": scores, "xgboost_wins": {metric: scores["xgboost"][metric] < scores["persistence"][metric] for metric in ("MAE", "RMSE", "MAPE_percent")}, "walk_forward_dates": {"start": predictions.issue_date.min(), "end": predictions.issue_date.max(), "rows": len(predictions)}}


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_experiments(pilot_dir: Path = PILOT_DIR, output_dir: Path = OUTPUT_DIR, *, model_factory: Callable[..., Any] | None = None) -> dict[str, Any]:
    pilot_dir, output_dir = Path(pilot_dir), Path(output_dir)
    observations_path = pilot_dir / "historical_observations.csv"
    observations = pd.read_csv(observations_path, dtype=str, keep_default_na=False)
    qualification = {h: pd.read_csv(pilot_dir / f"horizon_{h}_day_readiness.csv") for h in HORIZONS}
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_frames, metric_rows, errors, per_series = [], [], [], []
    prepared_by_horizon: dict[int, list[pd.DataFrame]] = {1: [], 7: []}
    source = observations.copy()
    for column in ("Min_Price", "Modal_Price", "Max_Price"):
        source[column] = pd.to_numeric(source[column], errors="coerce")
    source["Arrival_Date"] = pd.to_datetime(source.Arrival_Date, dayfirst=True, errors="coerce").dt.normalize()
    for horizon in HORIZONS:
        eligible = qualification[horizon].loc[qualification[horizon].predictive_experiment_eligible.astype(str).str.casefold().eq("true")]
        eligible.to_csv(output_dir / f"eligible_series_{horizon}_day.csv", index=False)
        for row in eligible.itertuples(index=False):
            market, variety = str(row.market_exact), str(row.variety_exact)
            pairs = prepare_exact_series(source, market, variety, horizon)
            if len(pairs):
                prepared_by_horizon[horizon].append(pairs.assign(district="Nadia", crop="Onion", horizon_days=horizon))
            try:
                result = evaluate_series(pairs, horizon, model_factory=model_factory)
            except ExperimentError as exc:
                result = {"status": "insufficient_data", "reason": str(exc)}
            item = {"district":"Nadia", "crop":"Onion", "market_exact":market, "variety_exact":variety, "horizon_days":horizon, "qualified":True, "source_pairs":len(pairs), "status":result["status"], "reason":result.get("reason", "")}
            if result["status"] == "evaluated":
                item.update({"split_counts":result["split_counts"], "aggregate_metrics_same_dates":result["aggregate_metrics_same_dates"], "xgboost_wins":result["xgboost_wins"], "walk_forward_dates":result["walk_forward_dates"]})
                pred = result.pop("predictions")
                prediction_frames.append(pred)
                for record in result["walk_forward_windows"]:
                    metric_rows.append({**item, **record})
                pred = pred.copy()
                pred["signed_error_persistence"] = pred.persistence_prediction - pred.actual_price
                pred["signed_error_xgboost"] = pred.xgboost_prediction - pred.actual_price
                pred["absolute_error_persistence"] = pred.signed_error_persistence.abs()
                pred["absolute_error_xgboost"] = pred.signed_error_xgboost.abs()
                pred["large_movement_20pct"] = (pred.actual_price_change.abs() / pred.persistence_prediction.abs().replace(0, np.nan)).ge(0.20)
                errors.append(pred)
            per_series.append(item)

    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    metrics = pd.DataFrame(metric_rows)
    error_frame = pd.concat(errors, ignore_index=True) if errors else pd.DataFrame()
    series_frame = pd.DataFrame(per_series)
    predictions.to_csv(output_dir / "walk_forward_predictions.csv", index=False)
    for horizon, frames in prepared_by_horizon.items():
        pd.concat(frames, ignore_index=True).to_csv(output_dir / f"prepared_exact_pairs_{horizon}_day.csv", index=False) if frames else pd.DataFrame().to_csv(output_dir / f"prepared_exact_pairs_{horizon}_day.csv", index=False)
    metrics.to_csv(output_dir / "walk_forward_window_metrics.csv", index=False)
    series_frame.to_csv(output_dir / "per_series_summary.csv", index=False)
    if len(error_frame):
        error_frame.to_csv(output_dir / "error_analysis.csv", index=False)

    aggregate = []
    if len(predictions):
        for (horizon, market, variety), group in predictions.groupby(["horizon_days", "market", "variety"], sort=True):
            for model, col in (("persistence", "persistence_prediction"), ("xgboost", "xgboost_prediction")):
                aggregate.append({"horizon_days":horizon,"market_exact":market,"variety_exact":variety,"model":model,**calculate_metrics(group.actual_price.to_numpy(), group[col].to_numpy())})
    aggregate_frame = pd.DataFrame(aggregate)
    aggregate_frame.to_csv(output_dir / "per_series_model_metrics.csv", index=False)
    overall=[]
    if len(predictions):
        for horizon, subset in predictions.groupby("horizon_days"):
            for model, col in (("persistence", "persistence_prediction"), ("xgboost", "xgboost_prediction")):
                overall.append({"horizon_days":horizon,"model":model,**calculate_metrics(subset.actual_price.to_numpy(), subset[col].to_numpy()),"series_count":int(subset[["market","variety"]].drop_duplicates().shape[0])})
    overall_frame=pd.DataFrame(overall)
    overall_frame.to_csv(output_dir / "aggregate_metrics.csv", index=False)
    errors_summary={"evaluated_forecasts":len(predictions),"large_movements_20pct":int(error_frame.large_movement_20pct.sum()) if len(error_frame) else 0,"persistence_underprediction_rows":int((error_frame.signed_error_persistence < 0).sum()) if len(error_frame) else 0,"persistence_overprediction_rows":int((error_frame.signed_error_persistence > 0).sum()) if len(error_frame) else 0,"xgboost_underprediction_rows":int((error_frame.signed_error_xgboost < 0).sum()) if len(error_frame) else 0,"xgboost_overprediction_rows":int((error_frame.signed_error_xgboost > 0).sum()) if len(error_frame) else 0,"repeated_target_price_rows":int(error_frame.actual_price.eq(error_frame.persistence_prediction).sum()) if len(error_frame) else 0,"forecast_rows_after_7_plus_day_reporting_gap":int(error_frame.source_gap_days.ge(7).sum()) if len(error_frame) else 0,"error_analysis_note":"20% movement, repeated target price, and source-gap flags are descriptive only; no causal attribution is made."}
    try:
        xgb_version = version("xgboost")
    except PackageNotFoundError:
        xgb_version = "unavailable"
    manifest={"experiment":"Nadia–Onion exact-series expanding walk-forward; isolated research; no production integration","created_utc":pd.Timestamp.now(tz="UTC").isoformat(),"source_observations":"../historical_observations.csv","source_sha256":_hash_file(observations_path),"qualification_files":{str(h):_hash_file(pilot_dir / f"horizon_{h}_day_readiness.csv") for h in HORIZONS},"prepared_datasets":{str(h):{"file":str(output_dir / f"prepared_exact_pairs_{h}_day.csv"),"sha256":_hash_file(output_dir / f"prepared_exact_pairs_{h}_day.csv"),"rows":sum(map(len,prepared_by_horizon[h]))} for h in HORIZONS},"eligible_series":{"1_day":int(len(qualification[1].loc[qualification[1].predictive_experiment_eligible.astype(str).str.casefold().eq("true")])),"7_day":int(len(qualification[7].loc[qualification[7].predictive_experiment_eligible.astype(str).str.casefold().eq("true")])),"evaluated":int(series_frame.status.eq("evaluated").sum()) if len(series_frame) else 0,"insufficient":int(series_frame.status.ne("evaluated").sum()) if len(series_frame) else 0},"conflict_policy":"Exclude all exact date/market/variety keys with multiple distinct source rows; do not average/select variants.","target_policy":"Exact calendar target date only; no interpolation or forward-fill.","split_policy":"Existing 70/15/15 unique-date chronological helper with horizon purge; score only test partition split into three expanding walk-forward windows; training target_date must be strictly before each evaluation window.","minimums":{"training_pairs":MIN_TRAIN,"rows_per_walk_forward_window":MIN_WINDOW_EVAL,"walk_forward_windows":WINDOWS},"models":{"persistence":"current known modal price at forecast issue date","xgboost":MODEL_PARAMETERS},"features":FEATURES,"weather_features":False,"software":{"python":__import__("sys").version,"pandas":pd.__version__,"numpy":np.__version__,"xgboost":xgb_version},"metrics":{"per_series":str(output_dir / "per_series_model_metrics.csv"),"aggregate":str(output_dir / "aggregate_metrics.csv")},"error_analysis":errors_summary,"status":"evaluated" if len(predictions) else "no_eligible_runs"}
    (output_dir / "dataset_manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=True)+"\n",encoding="utf-8")
    (output_dir / "configuration.json").write_text(json.dumps({"model_parameters":MODEL_PARAMETERS,"features":FEATURES,"horizons":HORIZONS,"walk_forward_windows":WINDOWS,"minimums":{"train":MIN_TRAIN,"window_eval":MIN_WINDOW_EVAL}},indent=2)+"\n",encoding="utf-8")
    xgb_wins={metric:sum(bool(item.get("xgboost_wins",{}).get(metric,False)) for item in per_series if item.get("status")=="evaluated") for metric in ("MAE","RMSE","MAPE_percent")}
    all_metric_wins=sum(all(bool(item.get("xgboost_wins",{}).get(metric,False)) for metric in ("MAE","RMSE","MAPE_percent")) for item in per_series if item.get("status")=="evaluated")
    summary={"series_evaluated":int(series_frame.status.eq("evaluated").sum()) if len(series_frame) else 0,"one_day_successful":int(series_frame.loc[series_frame.horizon_days.eq(1),"status"].eq("evaluated").sum()) if len(series_frame) else 0,"seven_day_successful":int(series_frame.loc[series_frame.horizon_days.eq(7),"status"].eq("evaluated").sum()) if len(series_frame) else 0,"xgboost_series_wins_by_metric":xgb_wins,"xgboost_series_wins_all_metrics":all_metric_wins,"promising_xgboost_series":all_metric_wins,"series_results":per_series,"aggregate_metrics":overall,"errors":errors_summary,"limitations":["Three walk-forward windows partition a single final holdout and are not independent seasonal replications.","Fixed XGBoost settings were not tuned on these holdout windows.","Weather features are excluded because agricultural weather mapping remains unresolved.","Experiment eligibility does not establish production readiness or predictive skill."]}
    (output_dir / "experiment_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=True)+"\n",encoding="utf-8")
    report=["NADIA–ONION EXPERIMENTAL FORECASTING — RESEARCH ONLY", "", f"Qualified exact-series runs evaluated: {summary['series_evaluated']} ({summary['one_day_successful']} one-day, {summary['seven_day_successful']} seven-day).", f"Fixed XGBoost wins by series: MAE={xgb_wins['MAE']}, RMSE={xgb_wins['RMSE']}, MAPE={xgb_wins['MAPE_percent']}; wins across all three metrics={all_metric_wins}.", "", "AGGREGATE OUT-OF-SAMPLE METRICS (same dates within each horizon)"]
    for row in overall:
        report.append(f"{row['horizon_days']}-day {row['model']}: n={row['observations']}, MAE={row['MAE']:.2f}, RMSE={row['RMSE']:.2f}, MAPE={row['MAPE_percent']:.3f}%, signed bias={row['Mean_Signed_Error']:.2f}; under/over={row['underprediction_count']}/{row['overprediction_count']}.")
    report.extend(["", "PER-SERIES MAE / RMSE / MAPE (walk-forward test predictions)"])
    for _, row in aggregate_frame.iterrows():
        report.append(f"{row['horizon_days']}-day {row['market_exact']} / {row['variety_exact']} / {row['model']}: {row['MAE']:.2f} / {row['RMSE']:.2f} / {row['MAPE_percent']:.3f}% (n={row['observations']}).")
    report.extend(["", f"Error audit: {json.dumps(errors_summary, sort_keys=True)}", "", "Per-window scores are in walk_forward_window_metrics.csv; predictions include actuals and both model outputs. Fixed parameters were not tuned against these held-out windows. Three windows partition one final test period, so they do not represent independent seasonal replications.", "", "No production artifacts, datasets, APIs, registry, or frontend behavior were changed."])
    (output_dir / "evaluation_report.txt").write_text("\n".join(report)+"\n",encoding="utf-8")
    return summary


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir",type=Path,default=PILOT_DIR)
    parser.add_argument("--output-dir",type=Path,default=OUTPUT_DIR)
    args=parser.parse_args()
    print(json.dumps(run_experiments(args.pilot_dir,args.output_dir),indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
