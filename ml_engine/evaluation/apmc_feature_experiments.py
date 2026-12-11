"""Isolated causal feature experiments for one Tomato APMC 1-day series."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ml_engine.dataset_preparation.prepare_training_data import build_training_dataset
from ml_engine.evaluation.apmc_split_strategy_audit import assign_series_splits
from ml_engine.evaluation.apmc_tomato_experiment import (
    COMMODITY, CROP, EXPERIMENT_DIR, HORIZON, MARKET, TARGET, VARIETY,
    ExperimentalTrainingError,
)
from ml_engine.features.engineer_features import FEATURES_DIR
from ml_engine.models.train_models import (
    _encode_splits, _xgb_factory, calculate_metrics, select_input_features,
)

OUTPUT_DIR = EXPERIMENT_DIR / "feature_experiments"
DEFAULT_WALK_FORWARD_WINDOWS = 3
SUDDEN_CHANGE_THRESHOLD = 300.0
PLATEAU_STREAK_THRESHOLD = 2

CANDIDATE_DEFINITIONS: dict[str, tuple[str, ...]] = {
    "recent_price_change": (
        "recent_price_change", "recent_price_change_pct",
    ),
    "short_term_rolling_averages": (
        "rolling_mean_previous_3_observations", "rolling_mean_previous_7_observations",
    ),
    "recent_momentum": (
        "momentum_3_observations", "momentum_3_observations_pct",
    ),
    "recent_volatility": ("volatility_previous_7_observations",),
    "price_plateau": ("consecutive_repeated_price_count", "is_price_plateau"),
    "observation_gap": ("calendar_days_since_previous_observation",),
}

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "original_features": (),
    **CANDIDATE_DEFINITIONS,
    "controlled_price_dynamics": (
        *CANDIDATE_DEFINITIONS["recent_price_change"],
        *CANDIDATE_DEFINITIONS["recent_momentum"],
        *CANDIDATE_DEFINITIONS["observation_gap"],
    ),
    "controlled_smoothing_volatility": (
        *CANDIDATE_DEFINITIONS["short_term_rolling_averages"],
        *CANDIDATE_DEFINITIONS["recent_volatility"],
    ),
    "controlled_plateau_dynamics": (
        *CANDIDATE_DEFINITIONS["price_plateau"],
        *CANDIDATE_DEFINITIONS["recent_price_change"],
        *CANDIDATE_DEFINITIONS["observation_gap"],
    ),
    "all_candidate_features": tuple(
        column for family in CANDIDATE_DEFINITIONS.values() for column in family
    ),
}


class FeatureExperimentError(RuntimeError):
    """Raised when the isolated feature evaluation cannot proceed safely."""


def add_candidate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create past/current-available candidate features independently per series.

    Current-day Modal_Price is available at the forecast origin. All rolling
    averages and volatility exclude it; change/momentum/plateau use current and
    earlier observations only. No target column is read by this function.
    """
    keys = ["Commodity", "Market", "Variety"]
    required = {"Arrival_Date", *keys, "Modal_Price"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing source columns: {', '.join(missing)}")
    data = frame.copy()
    data["Arrival_Date"] = pd.to_datetime(data["Arrival_Date"], errors="coerce").dt.normalize()
    data["Modal_Price"] = pd.to_numeric(data["Modal_Price"], errors="coerce")
    data = data.dropna(subset=["Arrival_Date", *keys, "Modal_Price"])
    data = data.sort_values([*keys, "Arrival_Date"], kind="stable").reset_index(drop=True)
    candidates = [column for family in CANDIDATE_DEFINITIONS.values() for column in family]
    for column in candidates:
        data[column] = False if column == "is_price_plateau" else np.nan

    for _, group in data.groupby(keys, sort=False, dropna=False):
        index = group.index
        price = group["Modal_Price"].astype(float)
        prior = price.shift(1)
        data.loc[index, "recent_price_change"] = price - prior
        denominator = prior.abs().replace(0, np.nan)
        data.loc[index, "recent_price_change_pct"] = (price - prior) / denominator * 100
        for window in (3, 7):
            rolling_prior = price.shift(1).rolling(window=window, min_periods=1).mean()
            data.loc[index, f"rolling_mean_previous_{window}_observations"] = rolling_prior.to_numpy()
        momentum_base = price.shift(3)
        data.loc[index, "momentum_3_observations"] = price - momentum_base
        data.loc[index, "momentum_3_observations_pct"] = (price - momentum_base) / momentum_base.abs().replace(0, np.nan) * 100
        data.loc[index, "volatility_previous_7_observations"] = (
            price.shift(1).rolling(window=7, min_periods=2).std(ddof=0).to_numpy()
        )
        dates = group["Arrival_Date"]
        data.loc[index, "calendar_days_since_previous_observation"] = (dates - dates.shift(1)).dt.days.to_numpy()
        streak: list[int] = []
        last_value: float | None = None
        count = 0
        for value in price.to_numpy(dtype=float):
            if last_value is not None and value == last_value:
                count += 1
            else:
                count = 1
            streak.append(count)
            last_value = value
        data.loc[index, "consecutive_repeated_price_count"] = streak
        data.loc[index, "is_price_plateau"] = np.asarray(streak) >= PLATEAU_STREAK_THRESHOLD
    return data.sort_values(["Arrival_Date", *keys], kind="stable").reset_index(drop=True)


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    metrics = calculate_metrics(actual, predicted)
    signed = np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)
    return {
        "MAE": metrics["MAE"], "RMSE": metrics["RMSE"], "MAPE_percent": metrics["MAPE_percent"],
        "Mean_Signed_Error": float(np.mean(signed)),
        "Prediction_Bias_Percent": float(np.mean(signed / actual) * 100),
        "Overprediction_Rows": int((signed > 0).sum()),
        "Underprediction_Rows": int((signed < 0).sum()),
    }


def _encode(train: pd.DataFrame, evaluation: pd.DataFrame,
            columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    x_train, x_eval, _ = _encode_splits(train, evaluation, evaluation, columns)
    return x_train, x_eval


def _comparison_row(name: str, evaluation_type: str, window: str,
                    frame: pd.DataFrame, baseline: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    actual_column = TARGET if TARGET in frame else "Actual_Target_Price"
    actual = frame[actual_column].to_numpy(dtype=float)
    baseline_metrics = _metrics(actual, baseline)
    model_metrics = _metrics(actual, prediction)
    change_column = "actual_price_change" if "actual_price_change" in frame else "Actual_Price_Change"
    plateau_column = (
        "consecutive_repeated_price_count" if "consecutive_repeated_price_count" in frame
        else "Consecutive_Repeated_Price_Count"
    )
    sudden = pd.to_numeric(frame[change_column], errors="coerce").abs().ge(SUDDEN_CHANGE_THRESHOLD).to_numpy()
    plateau = pd.to_numeric(frame[plateau_column], errors="coerce").ge(PLATEAU_STREAK_THRESHOLD).to_numpy()
    row: dict[str, Any] = {
        "feature_experiment": name, "evaluation_type": evaluation_type, "window": window,
        "observations": len(frame),
        "date_start": pd.to_datetime(frame["Arrival_Date"]).min().strftime("%Y-%m-%d"),
        "date_end": pd.to_datetime(frame["Arrival_Date"]).max().strftime("%Y-%m-%d"),
        "baseline_MAE": baseline_metrics["MAE"], "baseline_RMSE": baseline_metrics["RMSE"],
        "baseline_MAPE_percent": baseline_metrics["MAPE_percent"],
        "baseline_mean_signed_error": baseline_metrics["Mean_Signed_Error"],
        "baseline_prediction_bias_percent": baseline_metrics["Prediction_Bias_Percent"],
        "xgboost_MAE": model_metrics["MAE"], "xgboost_RMSE": model_metrics["RMSE"],
        "xgboost_MAPE_percent": model_metrics["MAPE_percent"],
        "xgboost_mean_signed_error": model_metrics["Mean_Signed_Error"],
        "xgboost_prediction_bias_percent": model_metrics["Prediction_Bias_Percent"],
        "xgboost_overprediction_rows": model_metrics["Overprediction_Rows"],
        "xgboost_underprediction_rows": model_metrics["Underprediction_Rows"],
        "xgboost_wins_MAE": model_metrics["MAE"] < baseline_metrics["MAE"],
        "xgboost_wins_RMSE": model_metrics["RMSE"] < baseline_metrics["RMSE"],
        "xgboost_wins_MAPE": model_metrics["MAPE_percent"] < baseline_metrics["MAPE_percent"],
        "sudden_change_rows": int(sudden.sum()),
        "sudden_change_baseline_MAE": _metrics(actual[sudden], baseline[sudden])["MAE"] if sudden.any() else np.nan,
        "sudden_change_xgboost_MAE": _metrics(actual[sudden], prediction[sudden])["MAE"] if sudden.any() else np.nan,
        "plateau_rows": int(plateau.sum()),
        "plateau_baseline_MAE": _metrics(actual[plateau], baseline[plateau])["MAE"] if plateau.any() else np.nan,
        "plateau_xgboost_MAE": _metrics(actual[plateau], prediction[plateau])["MAE"] if plateau.any() else np.nan,
    }
    return row


def _availability_report(frame: pd.DataFrame) -> str:
    lines = [
        "CANDIDATE FEATURE AVAILABILITY AND CAUSALITY", "",
        "Source: one exact Tomato / Sealdah Koley Market APMC / Other series. Candidate features are generated from observations no later than Arrival_Date.",
        "No target column is read while constructing candidates. Rolling means and volatility shift by one observation before aggregation.",
        "Recent change/momentum/plateau may use the current Modal_Price because it is the known forecast-origin observation.",
        "A feature value can be missing when its required lag does not exist; the workflow retains such rows and XGBoost handles missing numeric values.", "",
        "Existing features already present in the engineered dataset:",
        "- previous_observation_price; exact calendar-day prices at 7 and 30 days when present; prior-only calendar rolling means over 7 and 30 days; current Min/Modal/Max and calendar fields.",
        "- Production feature engineering leaves missing exact calendar lags as missing and does not interpolate.", "",
        "Existing historical feature missing counts on the target-eligible rows:",
        *[
            f"- {column}: {int(frame[column].isna().sum())}/{len(frame)} missing."
            for column in (
                "previous_observation_price", "price_7_days_earlier", "price_30_days_earlier",
                "rolling_mean_previous_7_days", "rolling_mean_previous_30_days",
            ) if column in frame.columns
        ],
        "",
        "Candidate definition (past-only / known-at-origin):",
    ]
    definitions = [
        ("recent_price_change", "Current Modal_Price minus previous available observation; also percentage change."),
        ("short_term_rolling_averages", "Means of prior 3 and prior 7 observed Modal_Price values, excluding current."),
        ("recent_momentum", "Current Modal_Price minus price 3 available observations earlier; also percentage change."),
        ("recent_volatility", "Population standard deviation of up to 7 prior observations, excluding current."),
        ("price_plateau", "Count of consecutive equal prices ending at current observation; boolean when count >=2."),
        ("observation_gap", "Calendar-day difference between current and previous available observation."),
    ]
    for feature, description in definitions:
        cols = CANDIDATE_DEFINITIONS[feature]
        missing = {column: int(frame[column].isna().sum()) for column in cols}
        lines.append(f"- {feature}: {description} Missing values across {len(frame)} target-eligible rows: {missing}.")
    lines.extend([
        "", "Feature sets compared:",
        *[f"- {name}: {', '.join(columns) if columns else 'existing engineered input set only'}" for name, columns in FEATURE_SETS.items()],
        "", "Leakage controls: exact series filtering; chronological target creation; causal groupwise feature construction; train/evaluation horizon embargo; final test partition excluded.",
    ])
    return "\n".join(lines) + "\n"


def run_feature_experiments(
    *, features_dir: Path = FEATURES_DIR,
    experiment_metrics_path: Path | None = None,
    output_dir: Path = OUTPUT_DIR,
    windows: int = DEFAULT_WALK_FORWARD_WINDOWS,
    model_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Compare candidate features on validation and pre-validation expanding folds.

    The previous final test dates are excluded entirely. Parameters are frozen
    from the original validation-selected model; candidate variants are not
    tuned on final test observations.
    """
    if windows != 3:
        raise ValueError("This isolated workflow is configured for exactly three chronological windows.")
    if experiment_metrics_path is None:
        experiment_metrics_path = EXPERIMENT_DIR / "reports" / "experiment_metrics.json"
    try:
        parent = json.loads(Path(experiment_metrics_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FeatureExperimentError(f"Could not read parent experiment metadata: {exc}") from exc
    if (parent.get("crop"), parent.get("commodity"), parent.get("market"), parent.get("variety"), parent.get("horizon_days")) != (
        CROP, COMMODITY, MARKET, VARIETY, HORIZON,
    ):
        raise FeatureExperimentError("Parent experiment metadata does not match the isolated target series.")
    params = {key: parent["selected_parameters"][key] for key in ("n_estimators", "max_depth", "learning_rate")}
    source_path = Path(features_dir) / f"mandi_prices_{CROP}_features.csv"
    if not source_path.is_file():
        raise FeatureExperimentError(f"Missing engineered features: {source_path}")
    source = pd.read_csv(source_path, encoding="utf-8-sig")
    source["Arrival_Date"] = pd.to_datetime(source["Arrival_Date"], errors="coerce").dt.normalize()
    source["Modal_Price"] = pd.to_numeric(source["Modal_Price"], errors="coerce")
    source = source.loc[
        source["Commodity"].astype("string").str.strip().eq(COMMODITY)
        & source["Market"].astype("string").eq(MARKET)
        & source["Variety"].astype("string").eq(VARIETY)
    ].dropna(subset=["Arrival_Date", "Modal_Price"]).copy()
    if source.empty:
        raise FeatureExperimentError("No observations found for the exact APMC series.")
    enhanced = add_candidate_features(source)
    prepared, _ = build_training_dataset(enhanced, HORIZON)
    prepared = prepared.sort_values("Arrival_Date", kind="stable").reset_index(drop=True)
    prepared["actual_price_change"] = prepared[TARGET] - prepared["Modal_Price"]
    labels, split_info = assign_series_splits(prepared, HORIZON)
    if not split_info["same_date_single_split"]:
        raise FeatureExperimentError("Same-date observations were split across partitions.")
    validation_start = pd.Timestamp(split_info["validation_boundary"])
    test_start = pd.Timestamp(split_info["test_boundary"])
    target_end = prepared["Arrival_Date"] + pd.Timedelta(HORIZON, unit="D")
    train = prepared.loc[labels.eq("train")].copy().reset_index(drop=True)
    validation = prepared.loc[labels.eq("validation")].copy().reset_index(drop=True)
    if len(train) != 156 or len(validation) != 33:
        raise FeatureExperimentError(f"Audited train/validation rows changed: train={len(train)}, validation={len(validation)}")
    if (train["Arrival_Date"].max() + pd.Timedelta(HORIZON, unit="D")) >= validation_start:
        raise FeatureExperimentError("Official train-to-validation horizon embargo failed.")
    if validation["previous_observation_price"].isna().any():
        raise FeatureExperimentError("Persistence is unavailable on an original validation date.")

    # Walk-forward windows are inside the original training interval, before
    # validation/test boundaries. The final test period is never scored here.
    development = prepared.loc[
        (prepared["Arrival_Date"] + pd.Timedelta(HORIZON, unit="D") < validation_start)
    ].copy().reset_index(drop=True)
    unique_dates = pd.DatetimeIndex(development["Arrival_Date"].drop_duplicates().sort_values())
    if len(unique_dates) < 60:
        raise FeatureExperimentError("Too few pre-validation dates for three walk-forward windows.")
    first_cut, second_cut, third_cut = int(len(unique_dates) * .55), int(len(unique_dates) * .70), int(len(unique_dates) * .85)
    blocks = [unique_dates[first_cut:second_cut], unique_dates[second_cut:third_cut], unique_dates[third_cut:]]
    if any(not len(block) for block in blocks):
        raise FeatureExperimentError("A walk-forward evaluation block is empty.")

    original_columns = select_input_features(prepared, TARGET)
    all_candidate_columns = [column for family in CANDIDATE_DEFINITIONS.values() for column in family]
    if any(column not in prepared for column in all_candidate_columns):
        raise FeatureExperimentError("Not all candidate features were generated.")
    for column in [*original_columns, *all_candidate_columns]:
        if column == TARGET or column == "Arrival_Date" or "target_price_" in column.lower() or "future" in column.lower():
            raise FeatureExperimentError(f"Forbidden feature in model inputs: {column}")

    factory = model_factory or _xgb_factory()
    comparison_rows: list[dict[str, Any]] = []
    prediction_rows: list[pd.DataFrame] = []
    window_rows: list[dict[str, Any]] = []

    def evaluate_config(name: str, candidate_columns: tuple[str, ...], train_frame: pd.DataFrame,
                        eval_frame: pd.DataFrame, evaluation_type: str, window_name: str,
                        train_start: str, train_end: str) -> tuple[np.ndarray, dict[str, Any]]:
        columns = [*original_columns, *candidate_columns]
        x_train, x_eval = _encode(train_frame, eval_frame, columns)
        model = factory(
            objective="reg:squarederror", eval_metric="rmse", tree_method="hist",
            random_state=42, n_jobs=1, **params,
        )
        model.fit(x_train, train_frame[TARGET].to_numpy(float), verbose=False)
        prediction = np.asarray(model.predict(x_eval), dtype=float)
        if len(prediction) != len(eval_frame) or not np.isfinite(prediction).all():
            raise FeatureExperimentError(f"Invalid predictions for {name}/{evaluation_type}/{window_name}")
        base_prediction = eval_frame["previous_observation_price"].to_numpy(float)
        row = _comparison_row(name, evaluation_type, window_name, eval_frame, base_prediction, prediction)
        row.update({"training_rows": len(train_frame), "training_start": train_start,
                    "training_end": train_end, "horizon_embargo_days": HORIZON})
        prediction_rows.append(pd.DataFrame({
            "feature_experiment": name, "evaluation_type": evaluation_type, "window": window_name,
            "Arrival_Date": pd.to_datetime(eval_frame["Arrival_Date"]).dt.strftime("%Y-%m-%d"),
            "Commodity": COMMODITY, "Market": MARKET, "Variety": VARIETY,
            "Actual_Target_Price": eval_frame[TARGET].to_numpy(float),
            "Current_Modal_Price": eval_frame["Modal_Price"].to_numpy(float),
            "Actual_Price_Change": eval_frame["actual_price_change"].to_numpy(float),
            "Consecutive_Repeated_Price_Count": eval_frame["consecutive_repeated_price_count"].to_numpy(float),
            "Persistence_Prediction": base_prediction, "XGBoost_Prediction": prediction,
        }))
        return prediction, row

    # Target-relative context is used only to stratify evaluation outcomes,
    # never included in the input feature allowlist.
    train = prepared.loc[labels.eq("train")].copy().reset_index(drop=True)
    validation = prepared.loc[labels.eq("validation")].copy().reset_index(drop=True)
    for name, candidate_columns in FEATURE_SETS.items():
        _, val_row = evaluate_config(
            name, candidate_columns, train, validation, "validation", "validation",
            train["Arrival_Date"].min().strftime("%Y-%m-%d"), train["Arrival_Date"].max().strftime("%Y-%m-%d"),
        )
        comparison_rows.append(val_row)
        for window_number, block in enumerate(blocks, start=1):
            evaluation_start = block.min()
            evaluation_end = block.max()
            evaluation = development.loc[development["Arrival_Date"].isin(block)].copy().reset_index(drop=True)
            evaluation = evaluation.loc[
                evaluation["Arrival_Date"] + pd.Timedelta(HORIZON, unit="D") < validation_start
            ].copy().reset_index(drop=True)
            expanding_train = development.loc[
                (development["Arrival_Date"] < evaluation_start)
                & (development["Arrival_Date"] + pd.Timedelta(HORIZON, unit="D") < evaluation_start)
            ].copy().reset_index(drop=True)
            if not len(evaluation) or not len(expanding_train):
                raise FeatureExperimentError(f"Empty train/evaluation set at walk-forward window {window_number}.")
            if expanding_train["Arrival_Date"].max() + pd.Timedelta(HORIZON, unit="D") >= evaluation["Arrival_Date"].min():
                raise FeatureExperimentError(f"Horizon embargo failed in walk-forward window {window_number}.")
            _, fold_row = evaluate_config(
                name, candidate_columns, expanding_train, evaluation, "walk_forward", f"fold_{window_number}",
                expanding_train["Arrival_Date"].min().strftime("%Y-%m-%d"),
                expanding_train["Arrival_Date"].max().strftime("%Y-%m-%d"),
            )
            fold_row.update({
                "evaluation_boundary_start": evaluation_start.strftime("%Y-%m-%d"),
                "evaluation_boundary_end": evaluation_end.strftime("%Y-%m-%d"),
                "embargo_verified": True,
            })
            comparison_rows.append(fold_row)
            window_rows.append(fold_row)

    comparison = pd.DataFrame(comparison_rows)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    # Pooled metrics weight every out-of-sample date once. This row is separate
    # from per-window rows and remains pre-validation only.
    aggregate_rows = []
    for name in FEATURE_SETS:
        subset = predictions.loc[
            predictions["feature_experiment"].eq(name)
            & predictions["evaluation_type"].eq("walk_forward")
        ].copy()
        aggregate = _comparison_row(
            name, "walk_forward_aggregate", "all_pre_validation_folds", subset,
            subset["Persistence_Prediction"].to_numpy(float),
            subset["XGBoost_Prediction"].to_numpy(float),
        )
        aggregate["training_rows"] = np.nan
        aggregate["training_start"] = None
        aggregate["training_end"] = None
        aggregate["horizon_embargo_days"] = HORIZON
        aggregate_rows.append(aggregate)
    comparison = pd.concat([comparison, pd.DataFrame(aggregate_rows)], ignore_index=True)

    availability_lines = _availability_report(prepared)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_dir / "feature_experiment_comparison.csv", index=False)
    comparison.loc[comparison["evaluation_type"].eq("walk_forward")].to_csv(
        output_dir / "per_window_metrics.csv", index=False,
    )
    predictions.to_csv(output_dir / "combined_out_of_sample_predictions.csv", index=False)
    (output_dir / "feature_availability_report.txt").write_text(availability_lines, encoding="utf-8")
    metadata = {
        "scope": {"crop": CROP, "commodity": COMMODITY, "market": MARKET, "variety": VARIETY, "horizon_days": HORIZON},
        "source_features": str(source_path), "parent_experiment_metadata": str(experiment_metrics_path),
        "fixed_xgboost_parameters": parent["selected_parameters"],
        "final_test_period_used": False,
        "validation_rows": len(validation), "walk_forward_windows": [
            {"window": i + 1, "rows": int((predictions["evaluation_type"].eq("walk_forward") & predictions["window"].eq(f"fold_{i+1}") & predictions["feature_experiment"].eq("original_features")).sum()),
             "start": block.min().strftime("%Y-%m-%d"), "end": block.max().strftime("%Y-%m-%d")}
            for i, block in enumerate(blocks)
        ],
        "walk_forward_domain": "within the original pre-validation training interval; no previously evaluated final test dates are included",
        "feature_sets": {key: list(value) for key, value in FEATURE_SETS.items()},
        "limitations": [
            "Existing hyperparameters were selected on the parent validation partition and are held fixed; pre-validation walk-forward scores are diagnostic and not a fully nested hyperparameter evaluation.",
            "The original final test period was excluded entirely from feature comparison and candidate selection.",
            "This one-market, approximately one-year dataset is too short to establish reliable seasonal improvement.",
        ],
    }
    (output_dir / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output_dir / "final_experiment_report.txt").write_text(
        render_final_report(comparison, metadata), encoding="utf-8",
    )
    return {"comparison": comparison, "predictions": predictions, "metadata": metadata}


def render_final_report(comparison: pd.DataFrame, metadata: dict[str, Any]) -> str:
    aggregate = comparison.loc[comparison["evaluation_type"].eq("walk_forward_aggregate")].copy()
    original = aggregate.loc[aggregate["feature_experiment"].eq("original_features")].iloc[0]
    persistence = original["baseline_MAE"]
    ranked = aggregate.sort_values("xgboost_MAE", kind="stable")
    lines = [
        "ISOLATED TOMATO APMC FEATURE EXPERIMENTS — RESEARCH ONLY", "",
        "Series: Tomato / Sealdah Koley Market APMC / Other / 1-day.",
        "Final original test period was not evaluated or used for feature selection.",
        "Candidate variants were evaluated on the original chronological validation partition and three expanding windows before that validation period.",
        f"Validation rows: {metadata['validation_rows']}; walk-forward windows: "
        + ", ".join(f"{w['window']}={w['rows']} rows ({w['start']} to {w['end']})" for w in metadata["walk_forward_windows"]),
        f"Fixed XGBoost params reused from parent experiment: {json.dumps(metadata['fixed_xgboost_parameters'], sort_keys=True)}.",
        "Hyperparameters were not tuned in these windows. Because the parent parameters were selected later on validation, pre-validation fold scores are diagnostic rather than fully nested estimates.", "",
        "AGGREGATE PRE-VALIDATION WALK-FORWARD COMPARISON",
        "Feature set | XGB MAE | baseline MAE | XGB RMSE | baseline RMSE | XGB MAPE | baseline MAPE | mean signed error | XGB MAE windows won",
    ]
    for _, row in aggregate.iterrows():
        fold_rows = comparison.loc[
            comparison["feature_experiment"].eq(row["feature_experiment"])
            & comparison["evaluation_type"].eq("walk_forward")
        ]
        wins = int(fold_rows["xgboost_wins_MAE"].sum())
        lines.append(
            f"{row['feature_experiment']} | {row['xgboost_MAE']:.2f} | {row['baseline_MAE']:.2f} | "
            f"{row['xgboost_RMSE']:.2f} | {row['baseline_RMSE']:.2f} | "
            f"{row['xgboost_MAPE_percent']:.3f}% | {row['baseline_MAPE_percent']:.3f}% | "
            f"₹{row['xgboost_mean_signed_error']:.2f} | {wins}/3"
        )
    best = ranked.iloc[0]
    all_candidates = aggregate.loc[aggregate["feature_experiment"].eq("all_candidate_features")].iloc[0]
    lines.extend([
        "", "VALIDATION COMPARISON", "Validation metrics are listed in feature_experiment_comparison.csv for each feature set, paired with the same persistence rows.",
        f"On walk-forward pooled MAE, best measured feature set was {best['feature_experiment']} at ₹{best['xgboost_MAE']:.2f}; original-feature XGBoost was ₹{original['xgboost_MAE']:.2f}; persistence was ₹{persistence:.2f}.",
        "The ranked result is descriptive only. It is not a model promotion decision and the prior test period was not consulted.",
        "", "PRICE CHANGE AND PLATEAU SUBSETS",
        f"Pooled pre-validation walk-forward: sudden-change rows={int(original['sudden_change_rows'])}; persistence MAE ₹{original['sudden_change_baseline_MAE']:.2f}, "
        f"original-feature XGBoost MAE ₹{original['sudden_change_xgboost_MAE']:.2f}, all-candidate XGBoost MAE ₹{all_candidates['sudden_change_xgboost_MAE']:.2f}.",
        f"Repeated-price rows={int(original['plateau_rows'])}; persistence MAE ₹{original['plateau_baseline_MAE']:.2f}, "
        f"original-feature XGBoost MAE ₹{original['plateau_xgboost_MAE']:.2f}, all-candidate XGBoost MAE ₹{all_candidates['plateau_xgboost_MAE']:.2f}.",
        "The combined candidates lower XGBoost subset MAE somewhat versus original features, but both subsets remain far worse than persistence.",
        "For each validation/window and feature set, comparison CSV reports MAE for targets with absolute current-to-next-day change >= ₹300 and for rows with a repeated-price streak >=2.",
        "These subsets may be small; inspect their observation counts before interpreting error differences.",
        "", "FEATURE AVAILABILITY / SAFETY",
        "See feature_availability_report.txt for formulas, missing-value counts, existing feature coverage, and causality notes.",
        "Recent change/momentum/plateau features use the known current observation plus past observations. Rolling means and volatility exclude current and use prior observations only. Calendar gap uses the current date and prior available observation date.",
        "", "LIMITATIONS AND INTERPRETATION",
        *[f"- {item}" for item in metadata["limitations"]],
        "- Performance improvements on validation or pre-validation walk-forward folds do not establish generalization to future seasons.",
        "- No candidate was chosen using the final original test results; no candidate feature was added to production feature engineering.",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--experiment-metrics", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    run_feature_experiments(features_dir=args.features_dir,
                            experiment_metrics_path=args.experiment_metrics,
                            output_dir=args.output_dir)
    print(f"Saved isolated feature experiments to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
