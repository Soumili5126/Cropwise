"""Isolated XGBoost experiment for Tomato / Sealdah APMC / Other, 1-day only."""
from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ml_engine.dataset_preparation.prepare_training_data import build_training_dataset
from ml_engine.evaluation.apmc_split_strategy_audit import (
    FEATURES_DIR, assign_series_splits,
)
from ml_engine.models.train_models import (
    DEFAULT_CANDIDATES, _encode_splits, _xgb_factory, calculate_metrics,
    select_input_features,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = PROJECT_ROOT / "ml_engine" / "evaluation" / "experiments" / "apmc_tomato_sealdah_other_1_day"
ARTIFACT_DIR = EXPERIMENT_DIR / "artifacts"
REPORT_DIR = EXPERIMENT_DIR / "reports"
CROP = "tomato"
COMMODITY = "Tomato"
MARKET = "Sealdah Koley Market APMC"
VARIETY = "Other"
HORIZON = 1
TARGET = "target_price_1_day"
EXPECTED_SPLIT_ROWS = {"train": 156, "validation": 33, "test": 34}


class ExperimentalTrainingError(RuntimeError):
    """Raised when the isolated experiment cannot be run safely."""


def _date_manifest(frame: pd.DataFrame) -> dict[str, Any]:
    dates = pd.to_datetime(frame["Arrival_Date"])
    return {
        "rows": int(len(frame)), "unique_dates": int(dates.nunique()),
        "start": dates.min().strftime("%Y-%m-%d") if len(dates) else None,
        "end": dates.max().strftime("%Y-%m-%d") if len(dates) else None,
    }


def _metric_subset(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    metrics = calculate_metrics(actual, predicted)
    return {key: metrics[key] for key in ("MAE", "RMSE", "MAPE_percent")}


def run_experiment(
    *,
    features_dir: Path = FEATURES_DIR,
    artifact_dir: Path = ARTIFACT_DIR,
    report_dir: Path = REPORT_DIR,
    candidates: tuple[dict[str, Any], ...] = DEFAULT_CANDIDATES,
    model_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Select on validation and evaluate once on the held-out test observations."""
    source_path = Path(features_dir) / f"mandi_prices_{CROP}_features.csv"
    if not source_path.is_file():
        raise ExperimentalTrainingError(f"Missing engineered feature data: {source_path}")
    try:
        source = pd.read_csv(source_path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ExperimentalTrainingError(f"Could not read feature data {source_path}: {exc}") from exc
    required = {
        "Arrival_Date", "Commodity", "Market", "Variety", "Modal_Price", "Min_Price", "Max_Price",
        "Source_Record_Count", "previous_observation_price", "year", "month", "day", "day_of_week",
        "day_of_year", "is_weekend", "price_7_days_earlier", "price_30_days_earlier",
        "rolling_mean_previous_7_days", "rolling_mean_previous_30_days",
    }
    missing = sorted(required - set(source.columns))
    if missing:
        raise ExperimentalTrainingError(f"Feature data is missing required columns: {', '.join(missing)}")
    source["Arrival_Date"] = pd.to_datetime(source["Arrival_Date"], errors="coerce").dt.normalize()
    source["Modal_Price"] = pd.to_numeric(source["Modal_Price"], errors="coerce")
    series = source.loc[
        source["Commodity"].astype("string").str.strip().eq(COMMODITY)
        & source["Market"].astype("string").eq(MARKET)
        & source["Variety"].astype("string").eq(VARIETY)
    ].dropna(subset=["Arrival_Date", "Modal_Price"]).sort_values("Arrival_Date", kind="stable")
    if series.empty:
        raise ExperimentalTrainingError(f"No observations for {COMMODITY}/{MARKET}/{VARIETY}")

    prepared, missing_targets = build_training_dataset(series, HORIZON)
    prepared = prepared.dropna(subset=[TARGET]).reset_index(drop=True)
    labels, split_details = assign_series_splits(prepared, HORIZON)
    parts = {name: prepared.loc[labels.eq(name)].copy().reset_index(drop=True)
             for name in ("train", "validation", "test")}
    counts = {name: len(part) for name, part in parts.items()}
    if counts != EXPECTED_SPLIT_ROWS:
        raise ExperimentalTrainingError(
            f"Audited per-series split changed: expected {EXPECTED_SPLIT_ROWS}, observed {counts}."
        )
    if not split_details["same_date_single_split"]:
        raise ExperimentalTrainingError("Rows sharing Arrival_Date were assigned to different partitions.")
    if not (split_details["train_target_max"] < split_details["validation_boundary"]
            and split_details["validation_target_max"] < split_details["test_boundary"]):
        raise ExperimentalTrainingError("Horizon embargo failed; refusing to train.")

    feature_columns = select_input_features(prepared, TARGET)
    if "Arrival_Date" in feature_columns or any(
        token in column.lower() for column in feature_columns
        for token in ("target_price_", "future", "next_price", "lead_price", "price_after")
    ):
        raise ExperimentalTrainingError("Forbidden future/date input feature detected.")
    x_train, x_validation, x_test = _encode_splits(
        parts["train"], parts["validation"], parts["test"], feature_columns,
    )
    y_train = parts["train"][TARGET].to_numpy(dtype=float)
    y_validation = parts["validation"][TARGET].to_numpy(dtype=float)
    y_test = parts["test"][TARGET].to_numpy(dtype=float)
    if parts["validation"]["previous_observation_price"].isna().any() or parts["test"]["previous_observation_price"].isna().any():
        raise ExperimentalTrainingError("Persistence baseline is unavailable on validation or test observations.")
    baseline_validation = _metric_subset(y_validation, parts["validation"]["previous_observation_price"].to_numpy(float))
    factory = model_factory or _xgb_factory()
    trials: list[dict[str, Any]] = []
    best_model, best_params, best_validation = None, None, float("inf")
    for params in candidates:
        model = factory(
            objective="reg:squarederror", eval_metric="rmse", tree_method="hist",
            random_state=42, n_jobs=1, **params,
        )
        model.fit(x_train, y_train, verbose=False)
        prediction = np.asarray(model.predict(x_validation), dtype=float)
        score = _metric_subset(y_validation, prediction)
        trials.append({"parameters": dict(params), "validation_metrics": score})
        if score["RMSE"] < best_validation:
            best_model, best_params, best_validation = model, dict(params), score["RMSE"]
    if best_model is None or best_params is None:
        raise ExperimentalTrainingError("No XGBoost candidates were evaluated.")

    # The test partition is first used after model selection is complete.
    xgb_test_prediction = np.asarray(best_model.predict(x_test), dtype=float)
    baseline_test_prediction = parts["test"]["previous_observation_price"].to_numpy(dtype=float)
    xgb_test_metrics = _metric_subset(y_test, xgb_test_prediction)
    baseline_test_metrics = _metric_subset(y_test, baseline_test_prediction)

    artifact_dir, report_dir = Path(artifact_dir), Path(report_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "tomato_sealdah_apmc_other_1_day_xgboost.json"
    booster_getter = getattr(best_model, "get_booster", None)
    booster = booster_getter() if callable(booster_getter) else best_model
    if not hasattr(booster, "save_model"):
        raise ExperimentalTrainingError("Selected model does not support JSON artifact saving.")
    booster.save_model(str(model_path))
    prediction_path = report_dir / "test_predictions.csv"
    pd.DataFrame({
        "Arrival_Date": parts["test"]["Arrival_Date"].dt.strftime("%Y-%m-%d"),
        "Commodity": COMMODITY, "Market": MARKET, "Variety": VARIETY,
        "Actual_Target_Price": y_test,
        "Persistence_Prediction": baseline_test_prediction,
        "XGBoost_Prediction": xgb_test_prediction,
    }).to_csv(prediction_path, index=False)

    winner = "XGBoost" if xgb_test_metrics["MAE"] < baseline_test_metrics["MAE"] else "Persistence baseline"
    try:
        xgboost_version = version("xgboost")
    except PackageNotFoundError:
        xgboost_version = "unknown"
    result = {
        "experiment_type": "isolated APMC research experiment; not production promotion",
        "crop": CROP, "commodity": COMMODITY, "market": MARKET, "variety": VARIETY,
        "horizon_days": HORIZON, "target": TARGET, "status": "trained",
        "source_features": str(source_path), "input_features": feature_columns,
        "encoded_input_features": x_train.columns.tolist(),
        "split_strategy": "per exact Commodity/Market/Variety series, chronological 70/15/15 on target-eligible dates",
        "horizon_embargo_days": HORIZON, "target_rows_without_previous_observation": missing_targets,
        "split_counts": counts,
        "split_dates": {name: _date_manifest(part) for name, part in parts.items()},
        "validation_boundary": str(split_details["validation_boundary"].date()),
        "test_boundary": str(split_details["test_boundary"].date()),
        "purged_rows": {"train": split_details["purged_train"], "validation": split_details["purged_validation"]},
        "embargo_verified": True,
        "parameters_tried_validation_only": trials,
        "software_versions": {"xgboost": xgboost_version, "pandas": pd.__version__},
        "selected_parameters": {
            "objective": "reg:squarederror", "eval_metric": "rmse", "tree_method": "hist",
            "random_state": 42, "n_jobs": 1, **best_params,
        },
        "validation_metrics": {
            "persistence_baseline": baseline_validation,
            "selected_xgboost": next(t["validation_metrics"] for t in trials if t["parameters"] == best_params),
        },
        "test_metrics_same_observations": {
            "persistence_baseline": baseline_test_metrics, "xgboost": xgb_test_metrics,
            "test_observations": len(parts["test"]), "better_by_mae": winner,
        },
        "artifacts": {"xgboost_model": str(model_path), "test_predictions": str(prediction_path)},
        "warnings": [
            "Only one approximately one-year series was evaluated; row-count thresholds do not ensure seasonal generalization.",
            "This isolated experiment does not change production APMC exclusions or model registry.",
        ],
    }
    json_path = report_dir / "experiment_metrics.json"
    json_path.write_text(json.dumps(result, indent=2, allow_nan=True), encoding="utf-8")
    txt_path = report_dir / "evaluation_report.txt"
    txt_path.write_text(render_report(result), encoding="utf-8")
    return result


def render_report(result: dict[str, Any]) -> str:
    metrics = result["test_metrics_same_observations"]
    base, xgb = metrics["persistence_baseline"], metrics["xgboost"]
    lines = [
        "ISOLATED APMC EXPERIMENT — RESEARCH ONLY / NOT FOR PRODUCTION", "",
        f"Series: {result['commodity']} / {result['market']} / {result['variety']}",
        f"Forecast: {result['horizon_days']} calendar day; target={result['target']}",
        f"Status: {result['status']}",
        f"Split counts: train={result['split_counts']['train']}, validation={result['split_counts']['validation']}, test={result['split_counts']['test']}",
    ]
    for split, dates in result["split_dates"].items():
        lines.append(f"{split.title()} dates: {dates['start']} to {dates['end']} ({dates['rows']} rows)")
    lines.extend([
        f"Embargo: verified={result['embargo_verified']}; {result['horizon_embargo_days']} day(s); "
        f"purged train={result['purged_rows']['train']}, validation={result['purged_rows']['validation']}",
        f"Validation parameter selection used {len(result['parameters_tried_validation_only'])} candidate(s); test data was held out until selection.",
        f"Validation persistence baseline metrics: {json.dumps(result['validation_metrics']['persistence_baseline'], sort_keys=True)}",
        f"Selected XGBoost validation metrics: {json.dumps(result['validation_metrics']['selected_xgboost'], sort_keys=True)}",
        "Validation candidate scores:",
        *[f"  {json.dumps(candidate['parameters'], sort_keys=True)} => "
          f"{json.dumps(candidate['validation_metrics'], sort_keys=True)}"
          for candidate in result["parameters_tried_validation_only"]],
        f"Selected XGBoost parameters: {json.dumps(result['selected_parameters'], sort_keys=True)}", "",
        "FINAL TEST METRICS (same observations)",
        f"Persistence baseline: MAE={base['MAE']:.4f}, RMSE={base['RMSE']:.4f}, MAPE={base['MAPE_percent']:.4f}%",
        f"XGBoost: MAE={xgb['MAE']:.4f}, RMSE={xgb['RMSE']:.4f}, MAPE={xgb['MAPE_percent']:.4f}%",
        f"Lower MAE: {metrics['better_by_mae']}", "",
        f"XGBoost version: {result['software_versions']['xgboost']}; pandas version: {result['software_versions']['pandas']}.",
        "Limitations: only one short APMC series was eligible by current row thresholds; a single test period is noisy and does not establish seasonal or future-year generalization.",
        "No other APMC combination was trained. Production artifacts, registry, APMC trainer exclusion, datasets, and prediction/API/frontend code were not modified.",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()
    result = run_experiment(features_dir=args.features_dir, artifact_dir=args.artifact_dir, report_dir=args.report_dir)
    print(render_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
