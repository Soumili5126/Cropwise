"""Expanding-window out-of-sample evaluation for the isolated Tomato APMC model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ml_engine.dataset_preparation.prepare_training_data import build_training_dataset
from ml_engine.dataset_preparation.validate_model_readiness import validate_historical_features
from ml_engine.evaluation.apmc_split_strategy_audit import FEATURES_DIR
from ml_engine.evaluation.apmc_tomato_experiment import (
    COMMODITY, CROP, EXPERIMENT_DIR, HORIZON, MARKET, TARGET, VARIETY,
    ExperimentalTrainingError,
)
from ml_engine.models.train_models import (
    _encode_splits, _xgb_factory, calculate_metrics,
    select_input_features,
)

WALK_FORWARD_DIR = EXPERIMENT_DIR / "walk_forward"
DEFAULT_WINDOWS = 3


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    all_metrics = calculate_metrics(actual, predicted)
    return {key: all_metrics[key] for key in ("MAE", "RMSE", "MAPE_percent")}


def _date_range(frame: pd.DataFrame) -> dict[str, Any]:
    dates = pd.to_datetime(frame["Arrival_Date"])
    return {
        "rows": len(frame), "unique_dates": int(dates.nunique()),
        "start": dates.min().strftime("%Y-%m-%d") if len(frame) else None,
        "end": dates.max().strftime("%Y-%m-%d") if len(frame) else None,
    }


def _encode_train_eval(train: pd.DataFrame, evaluation: pd.DataFrame,
                       features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    encoded_train, encoded_eval, _ = _encode_splits(train, evaluation, evaluation, features)
    return encoded_train, encoded_eval


def run_walk_forward(
    *,
    features_dir: Path = FEATURES_DIR,
    experiment_metrics_path: Path | None = None,
    output_dir: Path = WALK_FORWARD_DIR,
    windows: int = DEFAULT_WINDOWS,
    model_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Evaluate only the original held-out period in sequential expanding folds.

    Hyperparameters are fixed from the earlier train/validation experiment. The
    original validation interval is not scored again. Evaluation rows from an
    earlier fold enter training only after their labels are available before a
    later fold, preserving a realistic rolling update.
    """
    if windows < 2:
        raise ValueError("At least two evaluation windows are required")
    if experiment_metrics_path is None:
        experiment_metrics_path = EXPERIMENT_DIR / "reports" / "experiment_metrics.json"
    experiment_metrics_path = Path(experiment_metrics_path)
    try:
        experiment = json.loads(experiment_metrics_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ExperimentalTrainingError(f"Could not read original experiment metadata: {exc}") from exc
    if (experiment.get("crop"), experiment.get("commodity"), experiment.get("market"),
            experiment.get("variety"), experiment.get("horizon_days")) != (
            CROP, COMMODITY, MARKET, VARIETY, HORIZON):
        raise ExperimentalTrainingError("Experiment metadata does not match the one permitted APMC series/horizon.")
    params = {
        key: experiment["selected_parameters"][key]
        for key in ("n_estimators", "max_depth", "learning_rate")
    }
    test_start = pd.Timestamp(experiment["split_dates"]["test"]["start"])

    source_path = Path(features_dir) / f"mandi_prices_{CROP}_features.csv"
    if not source_path.is_file():
        raise ExperimentalTrainingError(f"Missing engineered features: {source_path}")
    source = pd.read_csv(source_path, encoding="utf-8-sig")
    source["Arrival_Date"] = pd.to_datetime(source["Arrival_Date"], errors="coerce").dt.normalize()
    source["Modal_Price"] = pd.to_numeric(source["Modal_Price"], errors="coerce")
    series = source.loc[
        source["Commodity"].astype("string").str.strip().eq(COMMODITY)
        & source["Market"].astype("string").eq(MARKET)
        & source["Variety"].astype("string").eq(VARIETY)
    ].dropna(subset=["Arrival_Date", "Modal_Price"]).sort_values("Arrival_Date", kind="stable")
    if series.empty:
        raise ExperimentalTrainingError("No rows exist for the exact Tomato APMC series.")
    history_check = validate_historical_features(series)
    invalid_history = {key: count for key, count in history_check.items() if count != 0}
    if invalid_history:
        raise ExperimentalTrainingError(f"Historical feature validation failed: {invalid_history}")

    prepared, _ = build_training_dataset(series, HORIZON)
    prepared = prepared.dropna(subset=[TARGET]).sort_values("Arrival_Date", kind="stable").reset_index(drop=True)
    # Restrict scoring to the original sealed test period; earlier validation
    # dates influenced parameter selection in the parent experiment.
    evaluation_pool = prepared.loc[prepared["Arrival_Date"] >= test_start].copy().reset_index(drop=True)
    if len(evaluation_pool) < windows * 2:
        raise ExperimentalTrainingError(
            f"Only {len(evaluation_pool)} post-validation target rows for {windows} windows."
        )
    if evaluation_pool["previous_observation_price"].isna().any():
        raise ExperimentalTrainingError("Persistence baseline is missing on one or more evaluation dates.")
    blocks = [block for block in np.array_split(np.arange(len(evaluation_pool)), windows) if len(block)]
    if len(blocks) != windows:
        raise ExperimentalTrainingError("Could not form the requested number of non-empty evaluation windows.")

    all_dates = pd.to_datetime(prepared["Arrival_Date"])
    target_end_dates = all_dates + pd.Timedelta(HORIZON, unit="D")
    feature_columns = select_input_features(prepared, TARGET)
    if "Arrival_Date" in feature_columns or TARGET in feature_columns or any(
        token in column.lower() for column in feature_columns
        for token in ("target_price_", "future", "next_price", "lead_price", "price_after")
    ):
        raise ExperimentalTrainingError("Forbidden date/target/future feature found in model inputs.")

    factory = model_factory or _xgb_factory()
    window_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    for fold_number, block in enumerate(blocks, start=1):
        evaluation = evaluation_pool.iloc[block].copy().reset_index(drop=True)
        eval_start = pd.Timestamp(evaluation["Arrival_Date"].min())
        # Strict inequality: training labels must resolve before this window begins.
        train_mask = (all_dates < eval_start) & (target_end_dates < eval_start)
        train = prepared.loc[train_mask].copy().reset_index(drop=True)
        if train.empty:
            raise ExperimentalTrainingError(f"Fold {fold_number} has no eligible training rows.")
        if not (pd.to_datetime(train["Arrival_Date"]).max() + pd.Timedelta(HORIZON, unit="D") < eval_start):
            raise ExperimentalTrainingError(f"Fold {fold_number} violates the target horizon embargo.")
        x_train, x_eval = _encode_train_eval(train, evaluation, feature_columns)
        model = factory(
            objective="reg:squarederror", eval_metric="rmse", tree_method="hist",
            random_state=42, n_jobs=1, **params,
        )
        model.fit(x_train, train[TARGET].to_numpy(dtype=float), verbose=False)
        actual = evaluation[TARGET].to_numpy(dtype=float)
        xgb_prediction = np.asarray(model.predict(x_eval), dtype=float)
        persistence_prediction = pd.to_numeric(
            evaluation["previous_observation_price"], errors="coerce"
        ).to_numpy(dtype=float)
        if len(xgb_prediction) != len(evaluation) or not np.isfinite(xgb_prediction).all():
            raise ExperimentalTrainingError(f"Fold {fold_number} returned invalid predictions.")
        base_metrics, xgb_metrics = _metrics(actual, persistence_prediction), _metrics(actual, xgb_prediction)
        train_dates = pd.to_datetime(train["Arrival_Date"])
        eval_dates = pd.to_datetime(evaluation["Arrival_Date"])
        train_target_max = (train_dates + pd.Timedelta(HORIZON, unit="D")).max()
        if not train_target_max < eval_dates.min():
            raise ExperimentalTrainingError(f"Fold {fold_number} training target reaches evaluation period.")
        window_rows.append({
            "window": fold_number,
            "training_rows": len(train), "training_start": train_dates.min().strftime("%Y-%m-%d"),
            "training_end": train_dates.max().strftime("%Y-%m-%d"),
            "training_latest_target_date": train_target_max.strftime("%Y-%m-%d"),
            "evaluation_rows": len(evaluation), "evaluation_start": eval_dates.min().strftime("%Y-%m-%d"),
            "evaluation_end": eval_dates.max().strftime("%Y-%m-%d"),
            "horizon_embargo_days": HORIZON,
            "embargo_verified": bool(train_target_max < eval_dates.min()),
            "persistence_MAE": base_metrics["MAE"], "persistence_RMSE": base_metrics["RMSE"],
            "persistence_MAPE_percent": base_metrics["MAPE_percent"],
            "xgboost_MAE": xgb_metrics["MAE"], "xgboost_RMSE": xgb_metrics["RMSE"],
            "xgboost_MAPE_percent": xgb_metrics["MAPE_percent"],
            "xgboost_wins_MAE": xgb_metrics["MAE"] < base_metrics["MAE"],
            "xgboost_wins_RMSE": xgb_metrics["RMSE"] < base_metrics["RMSE"],
            "xgboost_wins_MAPE": xgb_metrics["MAPE_percent"] < base_metrics["MAPE_percent"],
        })
        prediction_frames.append(pd.DataFrame({
            "window": fold_number,
            "Arrival_Date": eval_dates.dt.strftime("%Y-%m-%d"),
            "Commodity": COMMODITY, "Market": MARKET, "Variety": VARIETY,
            "Actual_Target_Price": actual,
            "Persistence_Prediction": persistence_prediction,
            "XGBoost_Prediction": xgb_prediction,
        }))

    predictions = pd.concat(prediction_frames, ignore_index=True)
    if predictions["Arrival_Date"].duplicated().any():
        raise ExperimentalTrainingError("Evaluation dates appear in more than one walk-forward window.")
    overall_base = _metrics(predictions["Actual_Target_Price"].to_numpy(), predictions["Persistence_Prediction"].to_numpy())
    overall_xgb = _metrics(predictions["Actual_Target_Price"].to_numpy(), predictions["XGBoost_Prediction"].to_numpy())
    wins = {
        metric: int(sum(bool(row[f"xgboost_wins_{metric}"]) for row in window_rows))
        for metric in ("MAE", "RMSE", "MAPE")
    }
    result = {
        "experiment_type": "isolated APMC expanding-window walk-forward; research only",
        "series": {"crop": CROP, "commodity": COMMODITY, "market": MARKET, "variety": VARIETY},
        "horizon_days": HORIZON,
        "source_features": str(source_path),
        "original_experiment_metadata": str(experiment_metrics_path),
        "parameter_selection": "Fixed to the prior train/validation-selected experiment parameters; no walk-forward window used for tuning.",
        "selected_parameters": experiment["selected_parameters"],
        "feature_columns": feature_columns,
        "windows": window_rows,
        "out_of_sample_observations": len(predictions),
        "aggregate_metrics_same_dates": {"persistence": overall_base, "xgboost": overall_xgb},
        "xgboost_window_wins": wins,
        "evaluation_period": _date_range(pd.DataFrame({"Arrival_Date": pd.to_datetime(predictions["Arrival_Date"])})),
        "historical_feature_validation_errors": history_check,
        "limitations": [
            "Evaluation is restricted to the original post-validation holdout period to keep all scored dates independent of prior parameter selection.",
            "The three windows partition one short contiguous holdout; they are not independent seasonal samples.",
            "Later windows expand training with earlier window labels only after those target dates are available.",
        ],
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(window_rows).to_csv(output_dir / "per_window_metrics.csv", index=False)
    predictions.to_csv(output_dir / "out_of_sample_predictions.csv", index=False)
    (output_dir / "experiment_metadata.json").write_text(json.dumps(result, indent=2, allow_nan=True), encoding="utf-8")
    (output_dir / "evaluation_report.txt").write_text(render_report(result), encoding="utf-8")
    return result


def render_report(result: dict[str, Any]) -> str:
    aggregate = result["aggregate_metrics_same_dates"]
    wins = result["xgboost_window_wins"]
    lines = [
        "APMC TOMATO 1-DAY WALK-FORWARD EVALUATION", "RESEARCH ONLY — no production promotion", "",
        f"Series: {result['series']['commodity']} / {result['series']['market']} / {result['series']['variety']}",
        "Horizon: 1 calendar day", f"Out-of-sample dates: {result['evaluation_period']['start']} to {result['evaluation_period']['end']} "
        f"({result['out_of_sample_observations']} observations)",
        "Evaluation protocol: three sequential windows; expanding training data; target-horizon embargo enforced.",
        result["parameter_selection"],
        f"Fixed parameters: {json.dumps(result['selected_parameters'], sort_keys=True)}", "",
        "PER-WINDOW RESULTS (paired observations)",
    ]
    for row in result["windows"]:
        lines.extend([
            f"Window {row['window']}: train={row['training_rows']} ({row['training_start']} to {row['training_end']}), "
            f"evaluation={row['evaluation_rows']} ({row['evaluation_start']} to {row['evaluation_end']})",
            f"  Embargo: latest training target {row['training_latest_target_date']} < "
            f"evaluation start {row['evaluation_start']} — {row['embargo_verified']}",
            f"  Persistence MAE/RMSE/MAPE: {row['persistence_MAE']:.3f} / {row['persistence_RMSE']:.3f} / {row['persistence_MAPE_percent']:.3f}%",
            f"  XGBoost MAE/RMSE/MAPE: {row['xgboost_MAE']:.3f} / {row['xgboost_RMSE']:.3f} / {row['xgboost_MAPE_percent']:.3f}%",
            f"  XGBoost wins MAE/RMSE/MAPE: {row['xgboost_wins_MAE']} / {row['xgboost_wins_RMSE']} / {row['xgboost_wins_MAPE']}",
        ])
    lines.extend([
        "", "AGGREGATE OUT-OF-SAMPLE METRICS (all paired dates)",
        f"Persistence MAE/RMSE/MAPE: {aggregate['persistence']['MAE']:.3f} / {aggregate['persistence']['RMSE']:.3f} / {aggregate['persistence']['MAPE_percent']:.3f}%",
        f"XGBoost MAE/RMSE/MAPE: {aggregate['xgboost']['MAE']:.3f} / {aggregate['xgboost']['RMSE']:.3f} / {aggregate['xgboost']['MAPE_percent']:.3f}%",
        f"XGBoost window wins: MAE {wins['MAE']}/{len(result['windows'])}, RMSE {wins['RMSE']}/{len(result['windows'])}, MAPE {wins['MAPE']}/{len(result['windows'])}.",
        "", "INTERPRETATION",
    ])
    better_mae = aggregate["xgboost"]["MAE"] < aggregate["persistence"]["MAE"]
    consistency = wins["MAE"]
    if better_mae and consistency == len(result["windows"]):
        lines.append("XGBoost improves aggregate MAE and wins in every window; gains are consistent across these windows.")
    elif better_mae and consistency > 0:
        lines.append("XGBoost improves aggregate MAE but does not win every window; the improvement is partly period-dependent.")
    elif better_mae:
        lines.append("XGBoost improves aggregate MAE despite no individual-window MAE wins; gains are concentrated in pooled error effects.")
    else:
        lines.append("XGBoost does not improve aggregate MAE over persistence in this walk-forward evaluation.")
    lines.extend(["", "LIMITATIONS", *[f"- {item}" for item in result["limitations"]],
                  "Three adjacent windows in one short holdout provide limited evidence about other seasons or future years."])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--experiment-metrics", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=WALK_FORWARD_DIR)
    parser.add_argument("--windows", type=int, default=DEFAULT_WINDOWS)
    args = parser.parse_args()
    result = run_walk_forward(
        features_dir=args.features_dir, experiment_metrics_path=args.experiment_metrics,
        output_dir=args.output_dir, windows=args.windows,
    )
    print(render_report(result))
    print(f"Saved walk-forward outputs to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
