"""Train leakage-safe baseline and XGBoost crop price experiments."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable
import warnings

import numpy as np
import pandas as pd

from ml_engine.dataset_preparation.validate_model_readiness import (
    CROPS,
    HISTORICAL_FEATURES,
    TRAINING_DIR,
    assign_chronological_splits,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAVED_MODELS_DIR = PROJECT_ROOT / "ml_engine" / "saved_models"
REPORTS_DIR = PROJECT_ROOT / "ml_engine" / "evaluation" / "reports"
HORIZONS = (1, 7)
MIN_TRAIN_ROWS = 30
MIN_VALIDATION_ROWS = 30
MIN_TEST_ROWS = 30
CALENDAR_FEATURES = ["year", "month", "day", "day_of_week", "day_of_year", "is_weekend"]
NUMERIC_FEATURES = [
    "Min_Price", "Modal_Price", "Max_Price", "Source_Record_Count",
    *CALENDAR_FEATURES, *sorted(HISTORICAL_FEATURES),
]
CATEGORICAL_FEATURES = ["Market", "Variety"]
FORBIDDEN_TOKENS = ("target_price_", "future", "next_price", "lead_price", "price_after")
DEFAULT_CANDIDATES = (
    {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.05},
    {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05},
    {"n_estimators": 150, "max_depth": 5, "learning_rate": 0.08},
)


class ModelTrainingError(RuntimeError):
    """Raised when an experiment cannot be trained or evaluated."""


@dataclass
class ExperimentData:
    frame: pd.DataFrame
    split_labels: pd.Series
    split_dates: dict[str, Any]
    eligible_combinations: list[tuple[str, str]]
    excluded_combinations: list[dict[str, Any]]


def target_column_for(horizon: int) -> str:
    if horizon == 1:
        return "target_price_1_day"
    if horizon == 7:
        return "target_price_7_days"
    raise ValueError("horizon must be 1 or 7")


def select_input_features(frame: pd.DataFrame, target_column: str) -> list[str]:
    """Return the explicit, legitimate feature allowlist; never infer from all columns."""
    candidates = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
    missing = [column for column in candidates if column not in frame.columns]
    if missing:
        raise ModelTrainingError(f"Missing model input features: {', '.join(missing)}")
    selected = [
        column for column in candidates
        if column != target_column and not any(token in column.lower() for token in FORBIDDEN_TOKENS)
    ]
    forbidden = [column for column in selected if column in {"Arrival_Date", target_column}]
    if forbidden:
        raise ModelTrainingError(f"Forbidden input feature(s): {', '.join(forbidden)}")
    return selected


def calculate_metrics(actual: Any, predicted: Any) -> dict[str, float]:
    """Calculate MAE, RMSE, percentage MAPE, and R² without sklearn dependency."""
    y_true = np.asarray(actual, dtype=float)
    y_pred = np.asarray(predicted, dtype=float)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("actual and predicted must have the same non-empty shape")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("actual and predicted values must be finite")
    error = y_true - y_pred
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    nonzero = y_true != 0
    mape = float(np.mean(np.abs(error[nonzero] / y_true[nonzero])) * 100) if nonzero.any() else float("nan")
    denominator = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1 - np.sum(error**2) / denominator) if denominator else float("nan")
    return {"MAE": mae, "RMSE": rmse, "MAPE_percent": mape, "R2": r2}


def prepare_experiment_data(frame: pd.DataFrame, horizon: int) -> ExperimentData:
    """Reuse readiness date split, exclude APMC and retain supported main combinations."""
    target = target_column_for(horizon)
    required = {"Arrival_Date", "Market", "Variety", "previous_observation_price", target}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ModelTrainingError(f"Missing required columns: {', '.join(missing)}")
    data = frame.copy()
    data["Arrival_Date"] = pd.to_datetime(data["Arrival_Date"], errors="coerce")
    data[target] = pd.to_numeric(data[target], errors="coerce")
    data["previous_observation_price"] = pd.to_numeric(data["previous_observation_price"], errors="coerce")
    data = data.dropna(subset=["Arrival_Date", "Market", "Variety", target])
    data = data.reset_index(drop=True)

    # Compute split dates on the source dataset first so APMC is not merged into,
    # or allowed to redefine, the selected main-market series.
    labels, split_dates = assign_chronological_splits(data, horizon)
    main_market = ~data["Market"].astype("string").str.contains(r"\bAPMC\b", case=False, na=False)
    train_labels = labels.eq("train")
    groups = data.groupby(["Market", "Variety"], dropna=False).size().index
    eligible: list[tuple[str, str]] = []
    excluded: list[dict[str, Any]] = []
    for market, variety in groups:
        combo = data["Market"].eq(market) & data["Variety"].eq(variety)
        train_count = int((combo & train_labels & main_market).sum())
        if "APMC" in str(market).upper():
            excluded.append({"Market": market, "Variety": variety, "reason": "APMC-labelled market excluded"})
        elif train_count < MIN_TRAIN_ROWS:
            excluded.append({"Market": market, "Variety": variety,
                             "reason": f"only {train_count} training rows (<{MIN_TRAIN_ROWS})"})
        else:
            eligible.append((str(market), str(variety)))
    eligible_mask = pd.Series(False, index=data.index)
    for market, variety in eligible:
        eligible_mask |= data["Market"].eq(market) & data["Variety"].eq(variety)
    selected = main_market & eligible_mask
    # A previous-observation baseline is defined only when its lag exists. This
    # identical row mask is used for baseline and XGBoost in all three splits.
    selected &= data["previous_observation_price"].notna()
    data = data.loc[selected].reset_index(drop=True)
    labels = labels.loc[selected].reset_index(drop=True)
    return ExperimentData(data, labels, split_dates, eligible, excluded)


def _encode_splits(train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame,
                   feature_columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One-hot encode using training categories only; unknown categories become zero."""
    encoded = []
    for part in (train, validation, test):
        values = part[feature_columns].copy()
        for column in CATEGORICAL_FEATURES:
            if column in values:
                values[column] = values[column].fillna("<missing>").astype(str)
        encoded.append(pd.get_dummies(values, columns=CATEGORICAL_FEATURES, dtype=float))
    train_x, validation_x, test_x = encoded
    columns = train_x.columns.tolist()
    return tuple(part.reindex(columns=columns, fill_value=0) for part in encoded)  # type: ignore[return-value]


def _date_manifest(frame: pd.DataFrame) -> dict[str, Any]:
    dates = pd.DatetimeIndex(frame["Arrival_Date"].drop_duplicates().sort_values())
    return {
        "row_count": int(len(frame)),
        "unique_date_count": int(len(dates)),
        "start": dates.min().strftime("%Y-%m-%d") if len(dates) else None,
        "end": dates.max().strftime("%Y-%m-%d") if len(dates) else None,
        "dates": [date.strftime("%Y-%m-%d") for date in dates],
    }


def _xgb_factory() -> Callable[..., Any]:
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise ModelTrainingError(
            "XGBoost is required. Install project dependencies with: "
            "python -m pip install -r requirements.txt"
        ) from exc
    return XGBRegressor


def train_experiment(
    crop: str,
    horizon: int,
    training_dir: Path = TRAINING_DIR,
    saved_models_dir: Path = SAVED_MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    candidates: tuple[dict[str, Any], ...] = DEFAULT_CANDIDATES,
    model_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Train/tune by validation, test once, save model artifacts and manifest."""
    crop = crop.lower()
    if crop not in CROPS:
        raise ValueError(f"crop must be one of: {', '.join(CROPS)}")
    target = target_column_for(horizon)
    input_path = training_dir / f"{crop}_{horizon}_day_training.csv"
    if not input_path.is_file():
        return {"crop": crop, "horizon_days": horizon, "status": "skipped", "reason": f"Missing {input_path}"}
    try:
        source = pd.read_csv(input_path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        return {"crop": crop, "horizon_days": horizon, "status": "skipped", "reason": str(exc)}

    experiment = prepare_experiment_data(source, horizon)
    if not experiment.eligible_combinations:
        return {"crop": crop, "horizon_days": horizon, "status": "skipped",
                "reason": "No non-APMC market-variety combination meets the training threshold",
                "excluded_combinations": experiment.excluded_combinations}
    data, labels = experiment.frame, experiment.split_labels
    split_frames = {name: data.loc[labels.eq(name)].copy() for name in ("train", "validation", "test")}
    insufficient = {
        name: len(part) for name, part in split_frames.items()
        if len(part) < {"train": MIN_TRAIN_ROWS, "validation": MIN_VALIDATION_ROWS,
                        "test": MIN_TEST_ROWS}[name]
    }
    if insufficient:
        return {"crop": crop, "horizon_days": horizon, "status": "skipped",
                "reason": f"Insufficient usable rows after market filtering and baseline alignment: {insufficient}",
                "eligible_combinations": experiment.eligible_combinations,
                "excluded_combinations": experiment.excluded_combinations,
                "split_row_counts": {name: len(part) for name, part in split_frames.items()}}

    feature_columns = select_input_features(data, target)
    train, validation, test = (split_frames[name] for name in ("train", "validation", "test"))
    encoded_train, encoded_validation, encoded_test = _encode_splits(
        train, validation, test, feature_columns
    )
    y_train = train[target].to_numpy(dtype=float)
    y_validation = validation[target].to_numpy(dtype=float)
    y_test = test[target].to_numpy(dtype=float)
    baseline_validation = calculate_metrics(y_validation, validation["previous_observation_price"])
    baseline_test = calculate_metrics(y_test, test["previous_observation_price"])

    factory = model_factory or _xgb_factory()
    selection: list[dict[str, Any]] = []
    best_model = None
    best_params = None
    best_score = float("inf")
    for params in candidates:
        model = factory(
            objective="reg:squarederror", eval_metric="rmse", tree_method="hist",
            random_state=42, n_jobs=1, **params,
        )
        model.fit(encoded_train, y_train, verbose=False)
        validation_prediction = np.asarray(model.predict(encoded_validation), dtype=float)
        validation_metrics = calculate_metrics(y_validation, validation_prediction)
        selection.append({"parameters": params, "validation_metrics": validation_metrics})
        if validation_metrics["RMSE"] < best_score:
            best_model, best_params, best_score = model, dict(params), validation_metrics["RMSE"]
    assert best_model is not None and best_params is not None
    # The held-out test is touched only after validation selection is complete.
    xgb_test_prediction = np.asarray(best_model.predict(encoded_test), dtype=float)
    xgb_test_metrics = calculate_metrics(y_test, xgb_test_prediction)
    xgb_validation_metrics = next(
        item["validation_metrics"] for item in selection if item["parameters"] == best_params
    )

    stem = f"{crop}_{horizon}_day"
    saved_models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    xgb_artifact = saved_models_dir / f"{stem}_xgboost.json"
    booster_getter = getattr(best_model, "get_booster", None)
    if callable(booster_getter):
        # Native Booster output avoids estimator metadata incompatibilities
        # across scikit-learn and XGBoost wrapper releases.
        booster_getter().save_model(str(xgb_artifact))
    else:
        best_model.save_model(str(xgb_artifact))
    baseline_artifact = saved_models_dir / f"{stem}_baseline.json"
    baseline_artifact.write_text(json.dumps({
        "model": "previous_available_modal_price_baseline",
        "prediction_column": "previous_observation_price",
        "target": target,
        "horizon_days": horizon,
    }, indent=2), encoding="utf-8")

    split_manifests = {name: _date_manifest(part) for name, part in split_frames.items()}
    manifest = {
        "crop": crop, "horizon_days": horizon, "target": target, "status": "trained",
        "source_dataset": str(input_path),
        "market_policy": "APMC-labelled markets excluded; market labels kept distinct",
        "eligible_market_variety_combinations": [
            {"Market": market, "Variety": variety} for market, variety in experiment.eligible_combinations
        ],
        "excluded_combinations": experiment.excluded_combinations,
        "input_features": feature_columns,
        "encoded_model_input_columns": encoded_train.columns.tolist(),
        "categorical_features_one_hot_encoded": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "xgboost_parameters": {
            "objective": "reg:squarederror", "eval_metric": "rmse", "tree_method": "hist",
            "random_state": 42, "n_jobs": 1, **best_params,
        },
        "validation_candidates": selection,
        "selected_validation_metrics": xgb_validation_metrics,
        "test_metrics_same_rows": {"baseline": baseline_test, "xgboost": xgb_test_metrics},
        "validation_metrics": {"baseline": baseline_validation, "xgboost": xgb_validation_metrics},
        "split_dates": split_manifests,
        "readiness_split_boundaries": {
            "validation_start": str(experiment.split_dates["validation_boundary"].date()),
            "test_start": str(experiment.split_dates["test_boundary"].date()),
            "purged_train_rows_before_market_filter": experiment.split_dates["purged_train"],
            "purged_validation_rows_before_market_filter": experiment.split_dates["purged_validation"],
        },
        "model_artifacts": {"xgboost": str(xgb_artifact), "baseline_definition": str(baseline_artifact)},
        "same_test_observation_count": len(test),
    }
    report_path = reports_dir / f"{stem}_report.json"
    report_path.write_text(json.dumps(manifest, indent=2, allow_nan=True), encoding="utf-8")
    return manifest


def run_all_experiments(
    training_dir: Path = TRAINING_DIR,
    saved_models_dir: Path = SAVED_MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    model_factory: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    results = []
    for crop in CROPS:
        for horizon in HORIZONS:
            result = train_experiment(
                crop, horizon, training_dir, saved_models_dir, reports_dir,
                model_factory=model_factory,
            )
            results.append(result)
            if result["status"] == "skipped":
                warnings.warn(f"Skipped {crop} {horizon}-day: {result['reason']}", RuntimeWarning)
            else:
                test = result["test_metrics_same_rows"]
                print(
                    f"{crop.title()} {horizon}-day: baseline MAE={test['baseline']['MAE']:.2f}, "
                    f"XGBoost MAE={test['xgboost']['MAE']:.2f}; "
                    f"test rows={result['same_test_observation_count']}"
                )
    summary_path = reports_dir / "training_experiments_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2, allow_nan=True), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR)
    parser.add_argument("--saved-models-dir", type=Path, default=SAVED_MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args(argv)
    try:
        results = run_all_experiments(args.training_dir, args.saved_models_dir, args.reports_dir)
    except ModelTrainingError as exc:
        parser.exit(2, f"Training error: {exc}\n")
    trained = sum(result["status"] == "trained" for result in results)
    return 0 if trained == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
