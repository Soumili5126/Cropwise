"""Validation-only ablations, recency experiments, and pre-test walk-forward evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.dataset_preparation.validate_model_readiness import CROPS, TRAINING_DIR
from ml_engine.evaluation.analyze_model_performance import percentage_change
from ml_engine.models.train_models import (
    REPORTS_DIR,
    SAVED_MODELS_DIR,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    _encode_splits,
    calculate_metrics,
    prepare_experiment_data,
    select_input_features,
    target_column_for,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = PROJECT_ROOT / "ml_engine" / "evaluation" / "experiments"
HALF_LIFE_CANDIDATES_DAYS = (365, 730, 1825)
DEFAULT_SEASONAL_COLUMN = "price_7_days_earlier"


def _xgb_class():
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise RuntimeError("XGBoost is required; install requirements.txt first") from exc
    return XGBRegressor


def encode_feature_splits(train: pd.DataFrame, validation: pd.DataFrame,
                          feature_columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One-hot encode categories using training categories and align validation."""
    categorical = [column for column in CATEGORICAL_FEATURES if column in feature_columns]
    parts = []
    for frame in (train, validation):
        selected = frame[feature_columns].copy()
        for column in categorical:
            selected[column] = selected[column].fillna("<missing>").astype(str)
        parts.append(pd.get_dummies(selected, columns=categorical, dtype=float))
    train_x, valid_x = parts
    return train_x, valid_x.reindex(columns=train_x.columns, fill_value=0)


def make_recency_weights(dates: Any, half_life_days: int) -> np.ndarray:
    """Exponential half-life weights, normalized to mean one."""
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    parsed = pd.to_datetime(pd.Series(dates), errors="coerce")
    if parsed.isna().any():
        raise ValueError("dates must all be valid")
    age = (parsed.max() - parsed).dt.total_seconds().to_numpy() / 86400
    weights = np.exp2(-age / half_life_days)
    return weights / weights.mean()


def _metrics(actual: pd.Series | np.ndarray, predicted: pd.Series | np.ndarray) -> dict[str, float]:
    return calculate_metrics(actual, predicted)


def _comparison_row(model: str, actual: np.ndarray, predicted: np.ndarray,
                    row_count: int, **extra: Any) -> dict[str, Any]:
    return {"model": model, "rows": int(row_count), **_metrics(actual, predicted), **extra}


def _importance_zero_features(crop: str, horizon: int, reports_dir: Path,
                              models_dir: Path, encoded_columns: list[str]) -> tuple[list[str], dict[str, float]]:
    import xgboost as xgb

    saved_manifest = json.loads((reports_dir / f"{crop}_{horizon}_day_report.json").read_text())
    booster = xgb.Booster()
    booster.load_model(str(models_dir / f"{crop}_{horizon}_day_xgboost.json"))
    gain_raw = booster.get_score(importance_type="gain")
    gain = {column: float(gain_raw.get(column, 0)) for column in encoded_columns}
    zero_encoded = [column for column, value in gain.items() if value == 0]
    base_features = saved_manifest["input_features"]
    zero_raw: list[str] = []
    for feature in base_features:
        if feature in CATEGORICAL_FEATURES:
            dummies = [column for column in encoded_columns if column.startswith(f"{feature}_")]
            if dummies and all(gain.get(column, 0) == 0 for column in dummies):
                zero_raw.append(feature)
        elif feature in zero_encoded:
            zero_raw.append(feature)
    return zero_raw, gain


def _fit_xgb(train_x: pd.DataFrame, y_train: np.ndarray, params: dict[str, Any],
             sample_weight: np.ndarray | None = None):
    model = _xgb_class()(
        objective="reg:squarederror", eval_metric="rmse", tree_method="hist",
        random_state=42, n_jobs=1, **params,
    )
    model.fit(train_x, y_train, sample_weight=sample_weight, verbose=False)
    return model


def _experiment_input(crop: str, horizon: int, training_dir: Path, reports_dir: Path,
                      models_dir: Path) -> tuple[pd.DataFrame, dict[str, Any], dict[str, pd.DataFrame], str]:
    training_path = training_dir / f"{crop}_{horizon}_day_training.csv"
    manifest_path = reports_dir / f"{crop}_{horizon}_day_report.json"
    frame = pd.read_csv(training_path, encoding="utf-8-sig")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prepared = prepare_experiment_data(frame, horizon)
    parts = {
        name: prepared.frame.loc[prepared.split_labels.eq(name)].copy().reset_index(drop=True)
        for name in ("train", "validation")
    }
    target = target_column_for(horizon)
    return prepared.frame, manifest, parts, target


def _validation_experiments(crop: str, horizon: int, full: pd.DataFrame,
                            manifest: dict[str, Any], parts: dict[str, pd.DataFrame], target: str,
                            reports_dir: Path, models_dir: Path) -> dict[str, Any]:
    train, validation = parts["train"], parts["validation"]
    feature_columns = list(manifest["input_features"])
    train_x, validation_x = encode_feature_splits(train, validation, feature_columns)
    if train_x.columns.tolist() != manifest["encoded_model_input_columns"]:
        raise ValueError(f"Encoded feature schema differs from saved model for {crop} {horizon}-day")
    y_train = train[target].to_numpy(dtype=float)
    y_validation = validation[target].to_numpy(dtype=float)
    persistence = validation["previous_observation_price"].to_numpy(dtype=float)
    params = {key: manifest["xgboost_parameters"][key]
              for key in ("n_estimators", "max_depth", "learning_rate")}

    base_model = _fit_xgb(train_x, y_train, params)
    base_prediction = base_model.predict(validation_x)
    validation_rows: list[dict[str, Any]] = [
        _comparison_row("persistence_baseline", y_validation, persistence, len(validation)),
        _comparison_row("saved_xgboost_parameters_retrained_train_only", y_validation,
                        base_prediction, len(validation)),
    ]

    zero_raw, gain = _importance_zero_features(
        crop, horizon, reports_dir, SAVED_MODELS_DIR if models_dir is None else models_dir,
        train_x.columns.tolist(),
    )
    ablations: dict[str, list[str]] = {
        "full_feature_set": [],
        "remove_zero_gain_features": zero_raw,
        "remove_Min_Price": ["Min_Price"],
        "remove_Modal_Price": ["Modal_Price"],
        "remove_Max_Price": ["Max_Price"],
        "remove_all_same_day_price_features": ["Min_Price", "Modal_Price", "Max_Price"],
    }
    ablation_rows: list[dict[str, Any]] = []
    for name, removed in ablations.items():
        remaining = [column for column in feature_columns if column not in removed]
        if not remaining:
            continue
        tr_x, va_x = encode_feature_splits(train, validation, remaining)
        model = _fit_xgb(tr_x, y_train, params)
        pred = model.predict(va_x)
        ablation_rows.append(_comparison_row(
            name, y_validation, pred, len(validation),
            removed_features=removed, input_feature_count=len(remaining),
        ))

    # Correlations use training rows only; the ablation scores above use validation.
    price_corr = train[["Min_Price", "Modal_Price", "Max_Price"]].apply(
        pd.to_numeric, errors="coerce"
    ).corr().round(4).to_dict()

    half_life_rows = []
    for half_life in HALF_LIFE_CANDIDATES_DAYS:
        weights = make_recency_weights(train.Arrival_Date, half_life)
        model = _fit_xgb(train_x, y_train, params, sample_weight=weights)
        pred = model.predict(validation_x)
        half_life_rows.append(_comparison_row(
            f"recency_weighted_half_life_{half_life}_days", y_validation, pred,
            len(validation), half_life_days=half_life,
        ))
    selected_recency = min(half_life_rows, key=lambda row: row["RMSE"])
    chosen_weights = make_recency_weights(train.Arrival_Date, selected_recency["half_life_days"])
    chosen_recency_model = _fit_xgb(train_x, y_train, params, sample_weight=chosen_weights)
    chosen_recency_pred = chosen_recency_model.predict(validation_x)
    validation_rows.append(_comparison_row(
        "validation_selected_recency_weighted_xgboost", y_validation,
        chosen_recency_pred, len(validation), half_life_days=selected_recency["half_life_days"],
    ))

    # Seasonal naive is evaluated on rows where its exact seven-day lag exists;
    # persistence and XGBoost are recomputed on this same comparison subset.
    seasonal_valid = validation[DEFAULT_SEASONAL_COLUMN].notna().to_numpy()
    seasonal_rows = []
    if seasonal_valid.any():
        actual = y_validation[seasonal_valid]
        seasonal = pd.to_numeric(validation.loc[seasonal_valid, DEFAULT_SEASONAL_COLUMN]).to_numpy(dtype=float)
        seasonal_rows.append(_comparison_row("seasonal_naive_exact_7_days_earlier", actual, seasonal, len(actual)))
        seasonal_rows.append(_comparison_row(
            "persistence_baseline_on_seasonal_comparable_rows", actual, persistence[seasonal_valid], len(actual)
        ))
        seasonal_rows.append(_comparison_row(
            "xgboost_on_seasonal_comparable_rows", actual, np.asarray(base_prediction)[seasonal_valid], len(actual)
        ))

    ablation_best = min(ablation_rows, key=lambda row: row["RMSE"])
    baseline_val = validation_rows[0]
    recency_val = validation_rows[-1]
    recommendations = []
    # Persistence remains the default unless another method beats it on both validation MAE and RMSE.
    for model_name, row in (("standard_xgboost", validation_rows[1]),
                            ("recency_weighted_xgboost", recency_val)):
        selected = model_name if row["MAE"] < baseline_val["MAE"] and row["RMSE"] < baseline_val["RMSE"] else "persistence_baseline"
        recommendations.append({"candidate": model_name, "validation_selection": selected,
                                "beats_persistence_on_both_mae_rmse": selected == model_name})
    seasonal_comparison = None
    if seasonal_rows:
        seasonal_metric, persistence_metric = seasonal_rows[0], seasonal_rows[1]
        seasonal_comparison = {
            "rows": seasonal_metric["rows"], "seasonal_naive": seasonal_metric,
            "persistence_same_rows": persistence_metric,
            "xgboost_same_rows": seasonal_rows[2],
            "recommended_over_persistence": (
                seasonal_metric["MAE"] < persistence_metric["MAE"]
                and seasonal_metric["RMSE"] < persistence_metric["RMSE"]
            ),
        }
    return {
        "validation_model_comparisons": validation_rows,
        "feature_ablations": ablation_rows,
        "zero_gain_raw_features_removed": zero_raw,
        "saved_xgboost_gain_by_encoded_feature": gain,
        "same_day_price_correlations_training_only": price_corr,
        "recency_half_life_candidates": half_life_rows,
        "selected_recency_half_life_days": selected_recency["half_life_days"],
        "seasonal_naive_validation_comparison": seasonal_comparison,
        "validation_recommendations": recommendations,
        "best_validation_ablation_by_rmse": ablation_best["model"],
        "validation_date_range": {
            "start": validation.Arrival_Date.min().strftime("%Y-%m-%d"),
            "end": validation.Arrival_Date.max().strftime("%Y-%m-%d"),
        },
    }


def _walk_forward(crop: str, horizon: int, full: pd.DataFrame, manifest: dict[str, Any],
                   target: str, half_life: int) -> list[dict[str, Any]]:
    """Three expanding-window validation folds ending before the sealed test period."""
    final_test_start = pd.Timestamp(manifest["readiness_split_boundaries"]["test_start"])
    dates = pd.DatetimeIndex(full.loc[full.Arrival_Date < final_test_start, "Arrival_Date"].drop_duplicates().sort_values())
    if len(dates) < 100:
        return [{"status": "skipped", "reason": "Fewer than 100 pre-test dates"}]
    n = len(dates)
    initial = int(n * 0.55)
    cut_a, cut_b = int(n * 0.70), int(n * 0.85)
    blocks = [(initial, cut_a), (cut_a, cut_b), (cut_b, n)]
    params = {key: manifest["xgboost_parameters"][key]
              for key in ("n_estimators", "max_depth", "learning_rate")}
    fold_results = []
    for fold_no, (start, end) in enumerate(blocks, start=1):
        validation_dates = dates[start:end]
        if not len(validation_dates):
            continue
        validation_start = validation_dates.min()
        train_dates = dates[:start]
        train = full.loc[
            full.Arrival_Date.isin(train_dates)
            & (full.Arrival_Date + pd.Timedelta(horizon, unit="D") < validation_start)
        ].copy()
        # Validation labels must also finish before the sealed test period. This
        # matters for the final pre-test fold, whose forecast targets otherwise
        # could land inside the test dates despite pre-test arrival dates.
        validation = full.loc[
            full.Arrival_Date.isin(validation_dates)
            & (full.Arrival_Date + pd.Timedelta(horizon, unit="D") < final_test_start)
        ].copy()
        common = validation["previous_observation_price"].notna() & validation[DEFAULT_SEASONAL_COLUMN].notna()
        validation = validation.loc[common].copy()
        if len(train) < 30 or len(validation) < 30:
            fold_results.append({"fold": fold_no, "status": "skipped", "train_rows": len(train),
                                 "validation_rows": len(validation), "reason": "insufficient rows"})
            continue
        features = select_input_features(full, target)
        train_x, validation_x = encode_feature_splits(train, validation, features)
        y_train = train[target].to_numpy(dtype=float)
        y_validation = validation[target].to_numpy(dtype=float)
        standard = _fit_xgb(train_x, y_train, params)
        weights = make_recency_weights(train.Arrival_Date, half_life)
        recency = _fit_xgb(train_x, y_train, params, sample_weight=weights)
        row_metrics = [
            _comparison_row("persistence_baseline", y_validation,
                            validation.previous_observation_price.to_numpy(dtype=float), len(validation)),
            _comparison_row("seasonal_naive_exact_7_days_earlier", y_validation,
                            validation[DEFAULT_SEASONAL_COLUMN].to_numpy(dtype=float), len(validation)),
            _comparison_row("standard_xgboost", y_validation,
                            standard.predict(validation_x), len(validation)),
            _comparison_row("recency_weighted_xgboost", y_validation,
                            recency.predict(validation_x), len(validation), half_life_days=half_life),
        ]
        fold_results.append({
            "fold": fold_no, "status": "evaluated",
            "train_start": train.Arrival_Date.min().strftime("%Y-%m-%d"),
            "train_end": train.Arrival_Date.max().strftime("%Y-%m-%d"),
            "validation_start": validation.Arrival_Date.min().strftime("%Y-%m-%d"),
            "validation_end": validation.Arrival_Date.max().strftime("%Y-%m-%d"),
            "train_target_embargo_days": horizon,
            "validation_target_embargo_days_before_final_test": horizon,
            "train_rows": len(train), "validation_rows_common_models": len(validation),
            "all_validation_dates_before_final_test": bool(validation.Arrival_Date.max() < final_test_start),
            "metrics": row_metrics,
        })
    return fold_results


def _recommendation(crop: str, horizon: int, validation: dict[str, Any], folds: list[dict[str, Any]]) -> str:
    baseline = validation["validation_model_comparisons"][0]
    xgb_row = validation["validation_model_comparisons"][1]
    recency_row = validation["validation_model_comparisons"][2]
    evaluated_folds = [fold for fold in folds if fold.get("status") == "evaluated"]
    winners = {model: 0 for model in ("persistence_baseline", "seasonal_naive_exact_7_days_earlier",
                                      "standard_xgboost", "recency_weighted_xgboost")}
    for fold in evaluated_folds:
        best = min(fold["metrics"], key=lambda item: item["RMSE"])["model"]
        winners[best] += 1

    # A validation win alone is not enough to displace the persistence benchmark.
    # Require both validation errors to improve and consistent wins on expanding windows.
    chosen = "persistence baseline (primary recommendation)"
    for row, model_name in ((xgb_row, "standard_xgboost"), (recency_row, "recency_weighted_xgboost")):
        validation_win = row["MAE"] < baseline["MAE"] and row["RMSE"] < baseline["RMSE"]
        fold_win = winners[model_name] >= 2
        if validation_win and fold_win:
            chosen = f"{model_name} (validation and at least two walk-forward RMSE wins)"
            break
    seasonal = validation["seasonal_naive_validation_comparison"]
    if (seasonal and seasonal["recommended_over_persistence"]
            and winners["seasonal_naive_exact_7_days_earlier"] >= 2):
        chosen += "; seasonal-naive also passes on its complete-lag validation subset and walk-forward"
    if evaluated_folds:
        chosen += f". Walk-forward RMSE winners: {winners}."
    return chosen


def run_experiments(training_dir: Path = TRAINING_DIR, models_dir: Path = SAVED_MODELS_DIR,
                    reports_dir: Path = REPORTS_DIR, output_dir: Path = EXPERIMENTS_DIR) -> dict[str, Any]:
    """Run all validation-only experiments and pre-final-test walk-forward folds."""
    output_dir.mkdir(parents=True, exist_ok=True)
    combined: dict[str, Any] = {"restriction": "final test dates excluded from every new experiment",
                                "experiments": []}
    feature_rows: list[dict[str, Any]] = []
    seasonal_rows: list[dict[str, Any]] = []
    recency_rows: list[dict[str, Any]] = []
    walk_rows: list[dict[str, Any]] = []
    recommendation_lines = [
        "MODEL RECOMMENDATIONS — VALIDATION AND PRE-TEST WALK-FORWARD ONLY",
        "The existing final test period is excluded from every new experiment and remains unchanged.",
        "Persistence remains the primary benchmark. Candidates are recommended only when validation MAE and RMSE both improve.",
    ]
    for crop in CROPS:
        for horizon in (1, 7):
            full, manifest, parts, target = _experiment_input(
                crop, horizon, training_dir, reports_dir, models_dir
            )
            validation = _validation_experiments(
                crop, horizon, full, manifest, parts, target, reports_dir, models_dir
            )
            folds = _walk_forward(
                crop, horizon, full, manifest, target,
                validation["selected_recency_half_life_days"],
            )
            recommendation = _recommendation(crop, horizon, validation, folds)
            record = {
                "crop": crop, "horizon_days": horizon,
                "test_boundary_excluded": manifest["readiness_split_boundaries"]["test_start"],
                "validation_experiments": validation,
                "walk_forward_folds": folds,
                "recommendation": recommendation,
            }
            combined["experiments"].append(record)
            recommendation_lines.append(f"\n{crop.title()} {horizon}-day: {recommendation}")
            for item in validation["feature_ablations"]:
                feature_rows.append({"crop": crop, "horizon_days": horizon, **item})
            for item in ([validation["seasonal_naive_validation_comparison"]]
                         if validation["seasonal_naive_validation_comparison"] else []):
                for model_key in ("seasonal_naive", "persistence_same_rows", "xgboost_same_rows"):
                    seasonal_rows.append({"crop": crop, "horizon_days": horizon, **item[model_key]})
            for item in validation["recency_half_life_candidates"]:
                recency_rows.append({"crop": crop, "horizon_days": horizon, **item})
            for fold in folds:
                if fold.get("status") == "evaluated":
                    for item in fold["metrics"]:
                        walk_rows.append({"crop": crop, "horizon_days": horizon,
                                          "fold": fold["fold"], **item})

    (output_dir / "validation_experiments.json").write_text(
        json.dumps(combined, indent=2, allow_nan=True), encoding="utf-8"
    )
    (output_dir / "model_recommendations.txt").write_text(
        "\n".join(recommendation_lines) + "\n", encoding="utf-8"
    )
    pd.DataFrame(feature_rows).to_csv(output_dir / "feature_ablation_comparison.csv", index=False)
    pd.DataFrame(seasonal_rows).to_csv(output_dir / "seasonal_naive_comparison.csv", index=False)
    pd.DataFrame(recency_rows).to_csv(output_dir / "recency_aware_comparison.csv", index=False)
    pd.DataFrame(walk_rows).to_csv(output_dir / "walk_forward_results.csv", index=False)
    return combined


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR)
    parser.add_argument("--models-dir", type=Path, default=SAVED_MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=EXPERIMENTS_DIR)
    args = parser.parse_args(argv)
    result = run_experiments(args.training_dir, args.models_dir, args.reports_dir, args.output_dir)
    print(f"Completed validation-only experiments for {len(result['experiments'])} crop/horizon pairs.")
    print(f"Saved new outputs to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
