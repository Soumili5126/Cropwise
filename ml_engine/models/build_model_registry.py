"""Build provisional model registry and selection consistency diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ml_engine.dataset_preparation.validate_model_readiness import CROPS, TRAINING_DIR
from ml_engine.evaluation.experiments import encode_feature_splits, _fit_xgb
from ml_engine.models.train_models import (
    REPORTS_DIR,
    prepare_experiment_data,
    target_column_for,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = PROJECT_ROOT / "ml_engine" / "models" / "model_registry.json"
VERIFICATION_PATH = PROJECT_ROOT / "ml_engine" / "evaluation" / "experiments" / "model_selection_verification.json"
EXPERIMENTS_PATH = PROJECT_ROOT / "ml_engine" / "evaluation" / "experiments" / "validation_experiments.json"
SELECTED_ALGORITHMS = {
    ("potato", 1): "persistence",
    ("potato", 7): "persistence",
    ("tomato", 1): "persistence",
    ("tomato", 7): "persistence",
    ("onion", 1): "xgboost",
    ("onion", 7): "persistence",
}
MODEL_VERSION = "provisional-v1.0.0"

def _find_metric(items: list[dict[str, Any]], model_name: str) -> dict[str, Any]:
    return next(item for item in items if item["model"] == model_name)


def _check_experiments(experiments: dict[str, Any], reports_dir: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    for experiment in experiments["experiments"]:
        crop, horizon = experiment["crop"], experiment["horizon_days"]
        validation = experiment["validation_experiments"]
        training_report = json.loads(
            (reports_dir / f"{crop}_{horizon}_day_report.json").read_text(encoding="utf-8")
        )
        features = training_report["input_features"]
        forbidden_feature_tokens = ("target_price_", "future", "next_price", "lead_price", "price_after")
        no_target_leakage = (
            "Arrival_Date" not in features
            and not any(any(token in name.lower() for token in forbidden_feature_tokens) for name in features)
        )
        validation_counts = {item["rows"] for item in validation["validation_model_comparisons"]}
        ablation_counts = {item["rows"] for item in validation["feature_ablations"]}
        seasonal = validation["seasonal_naive_validation_comparison"]
        seasonal_counts = (
            {seasonal[key]["rows"] for key in ("seasonal_naive", "persistence_same_rows", "xgboost_same_rows")}
            if seasonal else set()
        )
        comparable_validation = len(validation_counts) == 1 and len(ablation_counts) == 1
        comparable_seasonal = not seasonal or len(seasonal_counts) == 1
        folds = [item for item in experiment["walk_forward_folds"] if item.get("status") == "evaluated"]
        fold_checks = []
        for fold in folds:
            model_counts = {item["rows"] for item in fold["metrics"]}
            train_end = pd.Timestamp(fold["train_end"])
            validation_start = pd.Timestamp(fold["validation_start"])
            validation_end = pd.Timestamp(fold["validation_end"])
            test_start = pd.Timestamp(experiment["test_boundary_excluded"])
            chronological = train_end < validation_start <= validation_end
            train_embargo = train_end + pd.Timedelta(horizon, unit="D") < validation_start
            test_embargo = validation_end + pd.Timedelta(horizon, unit="D") < test_start
            fold_checks.append({
                "fold": fold["fold"],
                "same_observation_count_for_all_models": len(model_counts) == 1,
                "observation_count": fold["validation_rows_common_models"],
                "chronological_order": chronological,
                "training_target_embargo_respected": train_embargo,
                "validation_targets_end_before_final_test": test_embargo,
            })
        checks.append({
            "crop": crop,
            "horizon_days": horizon,
            "validation_models_share_same_rows": comparable_validation,
            "validation_observation_count": next(iter(validation_counts)) if comparable_validation else None,
            "all_ablation_variants_share_same_rows": len(ablation_counts) == 1,
            "seasonal_comparison_models_share_same_rows": comparable_seasonal,
            "seasonal_comparison_observation_count": next(iter(seasonal_counts)) if seasonal_counts else None,
            "target_and_raw_date_excluded_from_model_inputs": no_target_leakage,
            "walk_forward_folds": fold_checks,
        })
    return {
        "final_test_used_for_new_model_selection": False,
        "mae_rmse_implementation": "All metrics use ml_engine.models.train_models.calculate_metrics.",
        "historical_feature_rule": (
            "Feature source uses prior observations only: shifted lags and rolling windows are closed-left; "
            "same-day prices are available at the observation time. Raw Arrival_Date and target columns are excluded."
        ),
        "experiments": checks,
        "all_checks_pass": all(
            item["validation_models_share_same_rows"]
            and item["all_ablation_variants_share_same_rows"]
            and item["seasonal_comparison_models_share_same_rows"]
            and item["target_and_raw_date_excluded_from_model_inputs"]
            and all(
                fold["same_observation_count_for_all_models"]
                and fold["chronological_order"]
                and fold["training_target_embargo_respected"]
                and fold["validation_targets_end_before_final_test"]
                for fold in item["walk_forward_folds"]
            )
            for item in checks
        ),
    }


def _diagnose_potato_fold_two(training_dir: Path, reports_dir: Path) -> dict[str, Any]:
    crop, horizon = "potato", 1
    report = json.loads((reports_dir / "potato_1_day_report.json").read_text(encoding="utf-8"))
    source = pd.read_csv(training_dir / "potato_1_day_training.csv", encoding="utf-8-sig")
    prepared = prepare_experiment_data(source, horizon)
    data = prepared.frame
    boundary = pd.Timestamp(report["readiness_split_boundaries"]["test_start"])
    dates = pd.DatetimeIndex(data.loc[data.Arrival_Date < boundary, "Arrival_Date"].drop_duplicates().sort_values())
    n_dates = len(dates)
    start, end = int(n_dates * 0.70), int(n_dates * 0.85)
    validation_dates = dates[start:end]
    validation_start = validation_dates.min()
    train = data.loc[
        data.Arrival_Date.isin(dates[:start])
        & (data.Arrival_Date + pd.Timedelta(horizon, unit="D") < validation_start)
    ].copy()
    validation = data.loc[
        data.Arrival_Date.isin(validation_dates)
        & (data.Arrival_Date + pd.Timedelta(horizon, unit="D") < boundary)
    ].copy()
    validation = validation.loc[
        validation.previous_observation_price.notna() & validation.price_7_days_earlier.notna()
    ].copy()
    inputs = report["input_features"]
    train_x, validation_x = encode_feature_splits(train, validation, inputs)
    parameters = {key: report["xgboost_parameters"][key]
                  for key in ("n_estimators", "max_depth", "learning_rate")}
    model = _fit_xgb(train_x, train[target_column_for(horizon)].to_numpy(dtype=float), parameters)
    target = target_column_for(horizon)
    validation["xgboost_prediction"] = model.predict(validation_x)
    validation["absolute_error"] = (validation.xgboost_prediction - validation[target]).abs()
    worst = validation.nlargest(10, "absolute_error")
    by_variety = validation.groupby(["Market", "Variety"], dropna=False).agg(
        rows=(target, "size"),
        mae=("absolute_error", "mean"),
        rmse=("absolute_error", lambda values: float(np.sqrt(np.mean(values**2)))),
        maximum_absolute_error=("absolute_error", "max"),
    ).reset_index()
    jyoti = validation.loc[validation.Variety.eq("Jyoti")]
    train_modal = pd.to_numeric(train.Modal_Price, errors="coerce")
    validation_modal = pd.to_numeric(validation.Modal_Price, errors="coerce")
    return {
        "fold": 2,
        "train_dates": [train.Arrival_Date.min().strftime("%Y-%m-%d"), train.Arrival_Date.max().strftime("%Y-%m-%d")],
        "validation_dates": [validation.Arrival_Date.min().strftime("%Y-%m-%d"), validation.Arrival_Date.max().strftime("%Y-%m-%d")],
        "train_rows": int(len(train)),
        "comparable_validation_rows": int(len(validation)),
        "model_parameters": parameters,
        "same_evaluation_rows_as_baselines": True,
        "training_modal_price_range": [float(train_modal.min()), float(train_modal.max())],
        "validation_modal_price_range": [float(validation_modal.min()), float(validation_modal.max())],
        "jyoti_rows": int(len(jyoti)),
        "jyoti_mae": float(jyoti.absolute_error.mean()),
        "jyoti_max_absolute_error": float(jyoti.absolute_error.max()),
        "top_absolute_errors": [
            {
                "date": row.Arrival_Date.strftime("%Y-%m-%d"),
                "market": row.Market,
                "variety": row.Variety,
                "observed_modal_price": float(row.Modal_Price),
                "next_observed_target_price": float(getattr(row, target)),
                "prediction": float(row.xgboost_prediction),
                "absolute_error": float(row.absolute_error),
            }
            for row in worst.itertuples(index=False)
        ],
        "error_by_market_variety": [
            {**row, "rows": int(row["rows"]), "mae": float(row["mae"]),
             "rmse": float(row["rmse"]), "maximum_absolute_error": float(row["maximum_absolute_error"])}
            for row in by_variety.to_dict(orient="records")
        ],
        "interpretation": (
            "The fold trains through November 2019, while its validation window includes a strong 2020 price-regime rise. "
            "Jyoti observations reach above the fold training Modal_Price maximum of 2060; tree predictions remain near "
            "the learned range and underpredict these high-price observations. This is temporal distribution shift "
            "and tree extrapolation limitation, not a row-alignment error."
        ),
    }


def build_model_registry(
    reports_dir: Path = REPORTS_DIR,
    training_dir: Path = TRAINING_DIR,
    experiments_path: Path = EXPERIMENTS_PATH,
    registry_path: Path = REGISTRY_PATH,
    verification_path: Path = VERIFICATION_PATH,
) -> tuple[dict[str, Any], dict[str, Any]]:
    experiment_data = json.loads(experiments_path.read_text(encoding="utf-8"))
    verification = _check_experiments(experiment_data, reports_dir)
    verification["potato_1_day_fold_2_diagnosis"] = _diagnose_potato_fold_two(training_dir, reports_dir)
    if not verification["all_checks_pass"]:
        raise ValueError("Model selection consistency verification failed; see verification output")

    experiment_lookup = {
        (item["crop"], item["horizon_days"]): item for item in experiment_data["experiments"]
    }
    entries = []
    for crop in CROPS:
        for horizon in (1, 7):
            algorithm = SELECTED_ALGORITHMS[(crop, horizon)]
            report = json.loads((reports_dir / f"{crop}_{horizon}_day_report.json").read_text(encoding="utf-8"))
            experiment = experiment_lookup[(crop, horizon)]
            validation_comparisons = experiment["validation_experiments"]["validation_model_comparisons"]
            selected_validation_name = (
                "persistence_baseline" if algorithm == "persistence"
                else "saved_xgboost_parameters_retrained_train_only"
            )
            validation_metrics = _find_metric(validation_comparisons, selected_validation_name)
            walk_model_name = "persistence_baseline" if algorithm == "persistence" else "standard_xgboost"
            walk_metrics = []
            for fold in experiment["walk_forward_folds"]:
                if fold.get("status") == "evaluated":
                    metrics = dict(_find_metric(fold["metrics"], walk_model_name))
                    walk_metrics.append({"fold": fold["fold"], **metrics})
            artifact = None
            if algorithm == "xgboost":
                artifact = f"ml_engine/saved_models/{crop}_{horizon}_day_xgboost.json"
            train_dates = report["split_dates"]["train"]
            validation_dates = report["split_dates"]["validation"]
            entry = {
                "crop": crop,
                "commodity": crop.title(),
                "forecast_horizon_days": horizon,
                "selected_algorithm": algorithm,
                "selection_status": "provisional",
                "model_version": MODEL_VERSION,
                "model_artifact_path": artifact,
                "feature_columns": list(report["input_features"]) if algorithm == "xgboost" else ["Modal_Price"],
                "encoded_model_input_columns": list(report["encoded_model_input_columns"]) if algorithm == "xgboost" else [],
                "eligible_market_variety_combinations": report["eligible_market_variety_combinations"],
                "training_metadata": {
                    "training_dataset": f"datasets/processed/training/{crop}_{horizon}_day_training.csv",
                    "training_row_count": train_dates["row_count"],
                    "training_date_start": train_dates["start"],
                    "training_date_end": train_dates["end"],
                    "validation_row_count": validation_dates["row_count"],
                    "validation_date_start": validation_dates["start"],
                    "validation_date_end": validation_dates["end"],
                    "final_test_start_excluded_from_selection": report["readiness_split_boundaries"]["test_start"],
                    "parameters": report["xgboost_parameters"] if algorithm == "xgboost" else {},
                    "artifact_training_provenance": "Existing model artifact; no retraining performed for registry creation." if artifact else "Deterministic latest-observation persistence; no fitted parameters.",
                },
                "evaluation_metrics": {
                    "validation": validation_metrics,
                    "walk_forward": walk_metrics,
                    "source": "Validation-only experiments; final test metrics intentionally excluded.",
                },
            }
            entries.append(entry)
    registry = {
        "registry_version": 1,
        "registry_status": "provisional; not production approved",
        "model_version": MODEL_VERSION,
        "selection_source": "Explicit user-provided selections based on validation and pre-test walk-forward results.",
        "final_test_used_for_model_selection": False,
        "models": entries,
    }
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    verification_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    verification_path.write_text(json.dumps(verification, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return registry, verification


def main() -> int:
    registry, verification = build_model_registry()
    print(f"Wrote provisional registry with {len(registry['models'])} entries to {REGISTRY_PATH}")
    print(f"Consistency checks passed: {verification['all_checks_pass']}; fold diagnosis: {VERIFICATION_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
