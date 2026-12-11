"""Analyze saved crop-price experiments without refitting or tuning models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.dataset_preparation.validate_model_readiness import CROPS, TRAINING_DIR
from ml_engine.models.train_models import (
    REPORTS_DIR,
    SAVED_MODELS_DIR,
    _encode_splits,
    calculate_metrics,
    prepare_experiment_data,
    select_input_features,
    target_column_for,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_PATH = REPORTS_DIR / "model_performance_analysis.txt"
PLOTS_DIR = PROJECT_ROOT / "ml_engine" / "evaluation" / "plots"
HORIZONS = (1, 7)
PREDICTION_COLUMNS = ["Arrival_Date", "Market", "Variety", "split", "actual",
                      "baseline_prediction", "baseline_residual", "xgboost_prediction", "xgboost_residual"]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def percentage_change(baseline: float, model: float, lower_is_better: bool) -> float:
    """Percent improvement is positive; deterioration is negative."""
    if baseline == 0:
        return float("nan")
    delta = baseline - model if lower_is_better else model - baseline
    return float(delta / abs(baseline) * 100)


def residual_summary(actual: Any, predicted: Any) -> dict[str, float]:
    residual = np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)
    absolute = np.abs(residual)
    return {
        "mean_error_prediction_minus_actual": float(np.mean(residual)),
        "error_std": float(np.std(residual, ddof=1)) if len(residual) > 1 else 0.0,
        "median_error": float(np.median(residual)),
        "median_absolute_error": float(np.median(absolute)),
        "p90_absolute_error": float(np.quantile(absolute, 0.9)),
        "minimum_error": float(np.min(residual)),
        "maximum_error": float(np.max(residual)),
    }


def _load_xgboost_predictions(booster_path: Path, matrix: pd.DataFrame) -> np.ndarray:
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise RuntimeError("Install project requirements before analyzing saved XGBoost models") from exc
    booster = xgb.Booster()
    booster.load_model(str(booster_path))
    return np.asarray(booster.predict(xgb.DMatrix(matrix)), dtype=float)


def verify_previous_observation_baseline(training_rows: pd.DataFrame,
                                        feature_rows: pd.DataFrame) -> dict[str, int]:
    """Verify baseline lag equals the prior observed modal price in its series."""
    keys = ["Commodity", "Market", "Variety"]
    required_training = {"Arrival_Date", *keys, "previous_observation_price"}
    required_features = {"Arrival_Date", *keys, "Modal_Price"}
    if not required_training.issubset(training_rows.columns) or not required_features.issubset(feature_rows.columns):
        return {"checked_rows": 0, "mismatches": -1}
    source = feature_rows.copy()
    source["Arrival_Date"] = pd.to_datetime(source["Arrival_Date"], errors="coerce")
    source["Modal_Price"] = pd.to_numeric(source["Modal_Price"], errors="coerce")
    source = source.dropna(subset=["Arrival_Date", *keys, "Modal_Price"])
    expected_pieces = []
    for _, group in source.groupby(keys, sort=False, dropna=False):
        group = group.sort_values("Arrival_Date", kind="stable")
        expected_pieces.append(group[[*keys, "Arrival_Date"]].assign(
            expected_previous_modal=group["Modal_Price"].shift(1).to_numpy()
        ))
    expected = pd.concat(expected_pieces, ignore_index=True).set_index([*keys, "Arrival_Date"])[
        "expected_previous_modal"
    ]
    rows = training_rows.copy()
    rows["Arrival_Date"] = pd.to_datetime(rows["Arrival_Date"], errors="coerce")
    actual = pd.to_numeric(rows["previous_observation_price"], errors="coerce").to_numpy(dtype=float)
    lookup = pd.MultiIndex.from_frame(rows[[*keys, "Arrival_Date"]])
    expected_values = expected.reindex(lookup).to_numpy(dtype=float)
    checked = ~np.isnan(expected_values)
    mismatches = int((~np.isclose(actual[checked], expected_values[checked], rtol=1e-9,
                                  atol=1e-9, equal_nan=True)).sum())
    return {"checked_rows": int(checked.sum()), "mismatches": mismatches}


def _split_prediction_data(crop: str, horizon: int, training_dir: Path,
                           models_dir: Path, reports_dir: Path) -> tuple[pd.DataFrame, dict[str, Any], Any, dict[str, int]]:
    manifest = _load_json(reports_dir / f"{crop}_{horizon}_day_report.json")
    source = pd.read_csv(training_dir / f"{crop}_{horizon}_day_training.csv", encoding="utf-8-sig")
    experiment = prepare_experiment_data(source, horizon)
    feature_path = training_dir.parent / "features" / f"mandi_prices_{crop}_features.csv"
    if feature_path.is_file():
        source_features = pd.read_csv(feature_path, encoding="utf-8-sig")
        baseline_check = verify_previous_observation_baseline(experiment.frame, source_features)
    else:
        baseline_check = {"checked_rows": 0, "mismatches": -1}
    labels = experiment.split_labels
    target = target_column_for(horizon)
    features = select_input_features(experiment.frame, target)
    parts = {name: experiment.frame.loc[labels.eq(name)].copy() for name in ("train", "validation", "test")}
    encoded = _encode_splits(parts["train"], parts["validation"], parts["test"], features)
    booster_path = models_dir / f"{crop}_{horizon}_day_xgboost.json"
    predictions: list[pd.DataFrame] = []
    for name, matrix in zip(("train", "validation", "test"), encoded):
        part = parts[name].copy()
        y = part[target].to_numpy(dtype=float)
        baseline_prediction = part["previous_observation_price"].to_numpy(dtype=float)
        xgb_prediction = _load_xgboost_predictions(booster_path, matrix)
        prediction_rows = pd.DataFrame({
            "Arrival_Date": part["Arrival_Date"].to_numpy(),
            "Market": part["Market"].to_numpy(), "Variety": part["Variety"].to_numpy(),
            "split": name, "actual": y,
            "baseline_prediction": baseline_prediction,
            "baseline_residual": baseline_prediction - y,
            "xgboost_prediction": xgb_prediction,
            "xgboost_residual": xgb_prediction - y,
        })
        predictions.append(prediction_rows)
    prediction_frame = pd.concat(predictions, ignore_index=True)
    return prediction_frame, manifest, experiment, baseline_check


def _metrics_section(predictions: pd.DataFrame, split: str) -> dict[str, Any]:
    subset = predictions.loc[predictions["split"].eq(split)]
    actual = subset["actual"].to_numpy()
    baseline = subset["baseline_prediction"].to_numpy()
    xgb_pred = subset["xgboost_prediction"].to_numpy()
    baseline_metrics = calculate_metrics(actual, baseline)
    xgb_metrics = calculate_metrics(actual, xgb_pred)
    directions = {"MAE": True, "RMSE": True, "MAPE_percent": True, "R2": False}
    improvement = {
        metric: percentage_change(baseline_metrics[metric], xgb_metrics[metric], direction)
        for metric, direction in directions.items()
    }
    return {
        "row_count": len(subset), "baseline": baseline_metrics, "xgboost": xgb_metrics,
        "xgboost_percent_improvement_over_baseline": improvement,
        "baseline_residual_distribution": residual_summary(actual, baseline),
        "xgboost_residual_distribution": residual_summary(actual, xgb_pred),
    }


def _subgroup_metrics(predictions: pd.DataFrame) -> dict[str, Any]:
    test = predictions.loc[predictions["split"].eq("test")]
    summaries: dict[str, Any] = {}
    for dimension, keys in (("market", ["Market"]), ("variety", ["Variety"]),
                            ("market_variety", ["Market", "Variety"])):
        groups = {}
        for key, group in test.groupby(keys, dropna=False, sort=True):
            key_tuple = key if isinstance(key, tuple) else (key,)
            label = " / ".join(str(part) for part in key_tuple)
            groups[label] = {
                "rows": len(group),
                "baseline": calculate_metrics(group.actual, group.baseline_prediction),
                "xgboost": calculate_metrics(group.actual, group.xgboost_prediction),
                "baseline_residuals": residual_summary(group.actual, group.baseline_prediction),
                "xgboost_residuals": residual_summary(group.actual, group.xgboost_prediction),
            }
        summaries[dimension] = groups
    return summaries


def _feature_importance(models_dir: Path, crop: str, horizon: int,
                        encoded_columns: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    import xgboost as xgb

    booster = xgb.Booster()
    booster.load_model(str(models_dir / f"{crop}_{horizon}_day_xgboost.json"))
    raw_gain = booster.get_score(importance_type="gain")
    gain = {column: float(raw_gain.get(column, 0.0)) for column in encoded_columns}
    ordered = sorted(gain.items(), key=lambda item: item[1], reverse=True)
    total = sum(gain.values())
    importance = [
        {"feature": name, "gain": value, "gain_share_percent": value / total * 100 if total else 0.0}
        for name, value in ordered
    ]
    no_value = [name for name, value in ordered if value == 0]
    return importance, no_value


def _diagnostic_plot(predictions: pd.DataFrame, importance: list[dict[str, Any]],
                     crop: str, horizon: int, plots_dir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    test = predictions.loc[predictions["split"].eq("test")]
    figure = plt.figure(figsize=(13, 9), constrained_layout=True)
    grid = figure.add_gridspec(2, 2)
    actual_axis = figure.add_subplot(grid[0, :])
    residual_axis = figure.add_subplot(grid[1, 0])
    importance_axis = figure.add_subplot(grid[1, 1])
    actual = test.actual.to_numpy()
    low = float(min(actual.min(), test.baseline_prediction.min(), test.xgboost_prediction.min()))
    high = float(max(actual.max(), test.baseline_prediction.max(), test.xgboost_prediction.max()))
    actual_axis.scatter(actual, test.baseline_prediction, s=18, alpha=0.45, label="Previous-price baseline")
    actual_axis.scatter(actual, test.xgboost_prediction, s=18, alpha=0.45, label="XGBoost")
    actual_axis.plot([low, high], [low, high], color="black", linestyle="--", linewidth=1, label="Perfect prediction")
    actual_axis.set(title="Test actual vs predicted", xlabel="Actual target price", ylabel="Predicted price")
    actual_axis.legend()
    residual_axis.hist(test.baseline_residual, bins=35, alpha=0.55, label="Baseline")
    residual_axis.hist(test.xgboost_residual, bins=35, alpha=0.55, label="XGBoost")
    residual_axis.axvline(0, color="black", linestyle="--", linewidth=1)
    residual_axis.set(title="Test residual distribution (prediction − actual)", xlabel="Residual", ylabel="Count")
    residual_axis.legend()
    displayed = importance[:12]
    if displayed:
        names = [item["feature"] for item in reversed(displayed)]
        values = [item["gain"] for item in reversed(displayed)]
        importance_axis.barh(names, values, color="#3977a8")
    importance_axis.set(title="XGBoost feature importance (gain)", xlabel="Gain")
    figure.suptitle(f"{crop.title()} {horizon}-day model diagnostics")
    plots_dir.mkdir(parents=True, exist_ok=True)
    path = plots_dir / f"{crop}_{horizon}_day_diagnostics.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _format_metrics(metrics: dict[str, float]) -> str:
    return (f"MAE={metrics['MAE']:.3f}, RMSE={metrics['RMSE']:.3f}, "
            f"MAPE={metrics['MAPE_percent']:.3f}%, R²={metrics['R2']:.4f}")


def analyze_experiment(crop: str, horizon: int, training_dir: Path = TRAINING_DIR,
                       models_dir: Path = SAVED_MODELS_DIR, reports_dir: Path = REPORTS_DIR,
                       plots_dir: Path = PLOTS_DIR) -> tuple[dict[str, Any], str]:
    """Reproduce saved predictions and analyze one unchanged experiment."""
    predictions, manifest, experiment, baseline_check = _split_prediction_data(
        crop, horizon, training_dir, models_dir, reports_dir
    )
    metrics = {split: _metrics_section(predictions, split) for split in ("train", "validation", "test")}
    subgroups = _subgroup_metrics(predictions)
    importance, no_value = _feature_importance(
        models_dir, crop, horizon, manifest["encoded_model_input_columns"]
    )
    plot_path = _diagnostic_plot(predictions, importance, crop, horizon, plots_dir)
    prediction_path = reports_dir / f"{crop}_{horizon}_day_predictions.csv"
    predictions[PREDICTION_COLUMNS].to_csv(prediction_path, index=False, date_format="%Y-%m-%d")

    test_metrics = metrics["test"]
    baseline_test = test_metrics["baseline"]
    xgb_test = test_metrics["xgboost"]
    split_test_rows = manifest["same_test_observation_count"]
    if test_metrics["row_count"] != split_test_rows:
        raise ValueError(f"Reconstructed test row mismatch for {crop} {horizon}-day")

    training_mae = metrics["train"]["xgboost"]["MAE"]
    validation_mae = metrics["validation"]["xgboost"]["MAE"]
    test_mae = xgb_test["MAE"]
    train_test_ratio = test_mae / training_mae if training_mae else float("inf")
    overfit_flag = train_test_ratio >= 1.5 and test_mae > validation_mae
    analysis = {
        "crop": crop, "horizon_days": horizon,
        "metrics_by_split": metrics, "test_subgroup_metrics": subgroups,
        "feature_importance_gain": importance, "zero_gain_features": no_value,
        "xgboost_train_to_test_mae_ratio": train_test_ratio,
        "potential_overfitting_flag": overfit_flag,
        "same_test_observation_count": split_test_rows,
        "baseline_previous_observation_check": baseline_check,
        "xgboost_parameters": manifest["xgboost_parameters"],
        "validation_tuning_results": manifest["validation_candidates"],
        "eligible_market_variety_combinations": manifest["eligible_market_variety_combinations"],
        "prediction_comparison_csv": str(prediction_path),
        "diagnostic_chart": str(plot_path),
    }

    lines = [
        f"{crop.title()} {horizon}-day",
        f"Same test observations compared: {split_test_rows} (baseline and XGBoost use the identical rows)",
        f"Selected XGBoost parameters: {manifest['xgboost_parameters']}",
        f"Previous-observation baseline check: {baseline_check['mismatches']} mismatch(es) across "
        f"{baseline_check['checked_rows']} rows; test baseline is the previous_observation_price column.",
        "Metrics by chronological split:",
    ]
    for split in ("train", "validation", "test"):
        block = metrics[split]
        lines.append(f"  {split.title()} ({block['row_count']} rows):")
        lines.append(f"    Baseline: {_format_metrics(block['baseline'])}")
        lines.append(f"    XGBoost:  {_format_metrics(block['xgboost'])}")
        if split == "test":
            improvement = block["xgboost_percent_improvement_over_baseline"]
            lines.append("    XGBoost change vs baseline (positive is better): " + ", ".join(
                f"{name}={value:+.2f}%" for name, value in improvement.items()
            ))
        for model in ("baseline", "xgboost"):
            residual = block[f"{model}_residual_distribution"]
            lines.append(
                f"    {model.title()} residuals (predicted−actual): mean={residual['mean_error_prediction_minus_actual']:.2f}, "
                f"std={residual['error_std']:.2f}, median={residual['median_error']:.2f}, "
                f"median_abs={residual['median_absolute_error']:.2f}, p90_abs={residual['p90_absolute_error']:.2f}, "
                f"range=[{residual['minimum_error']:.2f}, {residual['maximum_error']:.2f}]"
            )
    lines.append("Test errors by market:")
    for name, group in subgroups["market"].items():
        lines.append(f"  {name} ({group['rows']} rows): baseline MAE={group['baseline']['MAE']:.2f}; XGBoost MAE={group['xgboost']['MAE']:.2f}")
    lines.append("Test errors by variety:")
    for name, group in subgroups["variety"].items():
        lines.append(f"  {name} ({group['rows']} rows): baseline MAE={group['baseline']['MAE']:.2f}; XGBoost MAE={group['xgboost']['MAE']:.2f}")
    lines.append("Test errors by market and variety:")
    for name, group in subgroups["market_variety"].items():
        lines.append(f"  {name} ({group['rows']} rows): baseline MAE={group['baseline']['MAE']:.2f}; XGBoost MAE={group['xgboost']['MAE']:.2f}")
    lines.append("Top XGBoost features by gain: " + ", ".join(
        f"{item['feature']} ({item['gain_share_percent']:.1f}%)" for item in importance[:8]
    ))
    lines.append("Zero-gain features: " + (", ".join(no_value) if no_value else "none"))
    lines.append(
        f"Overfitting screen: {'potential overfitting' if overfit_flag else 'no strong train/test overfit flag'}; "
        f"XGBoost train/test MAE ratio={train_test_ratio:.2f}, train={training_mae:.2f}, "
        f"validation={validation_mae:.2f}, test={test_mae:.2f}."
    )
    lines.append(f"Actual/predicted and residual chart: {plot_path}")
    lines.append(f"Per-row actual/predicted export: {prediction_path}")
    if crop == "potato" and horizon == 7:
        target_stats = predictions.groupby("split").actual.agg(["count", "mean", "median", "std"])
        lines.append("Potato 7-day diagnostic:")
        lines.append("  Target distribution by split: " + repr(target_stats.round(2).to_dict(orient="index")))
        lines.append("  Validation candidate scores (validation only): " + repr([
            {"parameters": item["parameters"], "RMSE": round(item["validation_metrics"]["RMSE"], 2),
             "MAE": round(item["validation_metrics"]["MAE"], 2)}
            for item in manifest["validation_candidates"]
        ]))
        lines.append(
            f"  Test MAE deterioration vs baseline: {abs(test_metrics['xgboost_percent_improvement_over_baseline']['MAE']):.2f}%; "
            f"validation already favored persistence (baseline RMSE={metrics['validation']['baseline']['RMSE']:.2f} "
            f"vs XGBoost RMSE={metrics['validation']['xgboost']['RMSE']:.2f}). Test target mean rose from "
            f"{target_stats.loc['train', 'mean']:.2f} in training to {target_stats.loc['test', 'mean']:.2f} in test, "
            f"and XGBoost test mean residual was {metrics['test']['xgboost_residual_distribution']['mean_error_prediction_minus_actual']:.2f} "
            "(negative means underprediction). These observed shifts plausibly explain the 7-day deterioration; "
            "this is an inference from the split results. The model also has a large train/holdout gap. "
            "No test-driven retuning was performed."
        )
    return analysis, "\n".join(lines)


def run_analysis(training_dir: Path = TRAINING_DIR, models_dir: Path = SAVED_MODELS_DIR,
                 reports_dir: Path = REPORTS_DIR, plots_dir: Path = PLOTS_DIR,
                 output_path: Path = ANALYSIS_PATH) -> str:
    """Run analysis for all six saved experiments and write a text report."""
    report_sections = [
        "CROP PRICE PREDICTION — MODEL PERFORMANCE ANALYSIS",
        "Predictions are reconstructed from saved artifacts. No model was refit and no test data was used for selection.",
        "Positive percentage change means XGBoost improved over baseline; negative means deterioration. For R², positive means increase.",
        "Residual is prediction minus actual. Metrics and residual distributions use matching observations.",
        "Potential-overfit flag is a screening heuristic (test MAE >= 1.5x train MAE and worse than validation), not proof; temporal drift can also widen the gap.",
        "The baseline is previous_observation_price (the previous available Modal_Price in the same Commodity/Market/Variety series).",
    ]
    analyses = []
    for crop in CROPS:
        for horizon in HORIZONS:
            analysis, section = analyze_experiment(crop, horizon, training_dir, models_dir, reports_dir, plots_dir)
            analyses.append(analysis)
            report_sections.append("\n" + section)
    report_sections.append("\nAnalysis outputs generated: six per-row prediction CSVs and six diagnostic PNG charts.")
    report_sections.append("Feature-value guidance: zero-gain features were unused by the fitted tree ensemble; nonzero gain is not causal evidence.")
    report_sections.append(
        "Suggested follow-up based on these results: keep persistence as the decision benchmark; "
        "do not prefer XGBoost for Potato 7-day while it loses on validation and test; use validation-only ablations "
        "for the zero-gain calendar/count/category columns and the highly dominant, correlated same-day Min/Modal/Max prices; "
        "test recency-aware training and seasonal-naive comparisons for long horizons; and run expanding-window walk-forward "
        "evaluation before treating one holdout period as representative. Keep the final test period untouched during those choices."
    )
    report = "\n".join(report_sections) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    (reports_dir / "model_performance_analysis.json").write_text(
        json.dumps(analyses, indent=2, allow_nan=True), encoding="utf-8"
    )
    print(report)
    print(f"Analysis report saved to: {output_path}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR)
    parser.add_argument("--models-dir", type=Path, default=SAVED_MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--plots-dir", type=Path, default=PLOTS_DIR)
    parser.add_argument("--output", type=Path, default=ANALYSIS_PATH)
    args = parser.parse_args(argv)
    run_analysis(args.training_dir, args.models_dir, args.reports_dir, args.plots_dir, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
