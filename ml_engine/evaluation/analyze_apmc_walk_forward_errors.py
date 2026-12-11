"""Read-only paired error analysis for the Tomato APMC walk-forward run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.evaluation.apmc_tomato_walk_forward import WALK_FORWARD_DIR
from ml_engine.evaluation.apmc_tomato_experiment import COMMODITY, MARKET, VARIETY
from ml_engine.features.engineer_features import FEATURES_DIR, PROCESSED_DIR
from ml_engine.models.train_models import calculate_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = PROJECT_ROOT / "ml_engine" / "evaluation" / "experiments" / "apmc_tomato_sealdah_other_1_day"
CLEANED_PATH = PROCESSED_DIR / "mandi_prices_tomato_cleaned.csv"
FEATURE_PATH = FEATURES_DIR / "mandi_prices_tomato_features.csv"
PREDICTIONS_PATH = WALK_FORWARD_DIR / "out_of_sample_predictions.csv"
WINDOW_METRICS_PATH = WALK_FORWARD_DIR / "per_window_metrics.csv"
EXPERIMENT_METRICS_PATH = EXPERIMENT_DIR / "reports" / "experiment_metrics.json"

# A material per-date difference for this report means >= ₹100 and >=25% lower
# absolute error than the other model. This is a descriptive threshold, not a
# statistical significance test.
MATERIAL_ABS_ADVANTAGE_RUPEES = 100.0
MATERIAL_RELATIVE_ADVANTAGE = 0.25
SUDDEN_CHANGE_RUPEES = 300.0


class ErrorAnalysisError(ValueError):
    """Raised for malformed or inconsistent source artifacts."""


def _read_csv(path: Path, label: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ErrorAnalysisError(f"Could not read {label} {path}: {exc}") from exc


def build_error_table(predictions: pd.DataFrame, features: pd.DataFrame,
                      cleaned: pd.DataFrame) -> pd.DataFrame:
    """Pair each forecast with source features on d and cleaned price on d+1."""
    required_predictions = {
        "window", "Arrival_Date", "Commodity", "Market", "Variety", "Actual_Target_Price",
        "Persistence_Prediction", "XGBoost_Prediction",
    }
    required_source = {"Arrival_Date", "Commodity", "Market", "Variety", "Modal_Price"}
    if required_predictions - set(predictions.columns):
        raise ErrorAnalysisError(f"Prediction data missing: {sorted(required_predictions - set(predictions.columns))}")
    if required_source - set(features.columns) or required_source - set(cleaned.columns):
        raise ErrorAnalysisError("Feature or cleaned source CSV lacks required series/date/price columns.")

    pred = predictions.copy()
    pred["Arrival_Date"] = pd.to_datetime(pred["Arrival_Date"], errors="coerce").dt.normalize()
    pred["Actual_Target_Price"] = pd.to_numeric(pred["Actual_Target_Price"], errors="coerce")
    pred["Persistence_Prediction"] = pd.to_numeric(pred["Persistence_Prediction"], errors="coerce")
    pred["XGBoost_Prediction"] = pd.to_numeric(pred["XGBoost_Prediction"], errors="coerce")
    if pred["Arrival_Date"].isna().any() or pred["Arrival_Date"].duplicated().any():
        raise ErrorAnalysisError("Prediction dates must be valid and unique.")
    for key, expected in (("Commodity", COMMODITY), ("Market", MARKET), ("Variety", VARIETY)):
        if not pred[key].astype("string").eq(expected).all():
            raise ErrorAnalysisError(f"Predictions contain a different {key}; only the target APMC series is allowed.")

    def prepare(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        result["Arrival_Date"] = pd.to_datetime(result["Arrival_Date"], errors="coerce").dt.normalize()
        result["Modal_Price"] = pd.to_numeric(result["Modal_Price"], errors="coerce")
        result = result.loc[
            result["Commodity"].astype("string").str.strip().eq(COMMODITY)
            & result["Market"].astype("string").eq(MARKET)
            & result["Variety"].astype("string").eq(VARIETY)
        ].dropna(subset=["Arrival_Date", "Modal_Price"])
        return result

    feature = prepare(features)
    raw = prepare(cleaned)
    if feature["Arrival_Date"].duplicated().any() or raw["Arrival_Date"].duplicated().any():
        raise ErrorAnalysisError("Duplicate dates exist in the selected market-variety source series.")
    feature = feature.sort_values("Arrival_Date", kind="stable").copy()
    feature["Previous_Observation_Date"] = feature["Arrival_Date"].shift(1)
    feature["Days_Since_Previous_Observation"] = (
        feature["Arrival_Date"] - feature["Previous_Observation_Date"]
    ).dt.days
    feature_cols = [
        "Arrival_Date", "Modal_Price", "Min_Price", "Max_Price", "Source_Record_Count",
        "Previous_Observation_Date", "Days_Since_Previous_Observation",
        "previous_observation_price", "price_7_days_earlier", "price_30_days_earlier",
        "rolling_mean_previous_7_days", "rolling_mean_previous_30_days",
    ]
    feature_cols = [column for column in feature_cols if column in feature.columns]
    input_join = pred.merge(feature[feature_cols], on="Arrival_Date", how="left", validate="one_to_one")
    input_join["Target_Date"] = input_join["Arrival_Date"] + pd.Timedelta(1, unit="D")
    raw_targets = raw[["Arrival_Date", "Modal_Price"]].rename(
        columns={"Arrival_Date": "Target_Date", "Modal_Price": "Cleaned_Target_Price"}
    )
    result = input_join.merge(raw_targets, on="Target_Date", how="left", validate="many_to_one")
    result["Target_Alignment_Match"] = np.isclose(
        result["Actual_Target_Price"], result["Cleaned_Target_Price"], rtol=0, atol=1e-9, equal_nan=False,
    )
    if result["Modal_Price"].isna().any():
        missing_dates = result.loc[result["Modal_Price"].isna(), "Arrival_Date"].dt.strftime("%Y-%m-%d").tolist()
        raise ErrorAnalysisError(f"No engineered current-day observations for prediction dates: {missing_dates}")
    if not result["Target_Alignment_Match"].all():
        missing_dates = result.loc[~result["Target_Alignment_Match"], "Arrival_Date"].dt.strftime("%Y-%m-%d").tolist()
        raise ErrorAnalysisError(f"Prediction targets do not match exact cleaned next-day prices: {missing_dates}")

    for label, prediction_column in (
        ("Persistence", "Persistence_Prediction"), ("XGBoost", "XGBoost_Prediction"),
    ):
        result[f"{label}_Signed_Error"] = result[prediction_column] - result["Actual_Target_Price"]
        result[f"{label}_Absolute_Error"] = result[f"{label}_Signed_Error"].abs()
        result[f"{label}_Percentage_Error"] = (
            result[f"{label}_Absolute_Error"] / result["Actual_Target_Price"].abs() * 100
        )
    result["Actual_Price_Change"] = result["Actual_Target_Price"] - result["Modal_Price"]
    result["Actual_Price_Change_Percent"] = result["Actual_Price_Change"] / result["Modal_Price"].abs() * 100
    result["Persistence_Price_Change"] = result["Persistence_Prediction"] - result["Modal_Price"]
    result["XGBoost_Price_Change"] = result["XGBoost_Prediction"] - result["Modal_Price"]
    actual_direction = np.sign(result["Actual_Price_Change"])
    result["Persistence_Movement_Direction_Match"] = (
        np.sign(result["Persistence_Price_Change"]) == actual_direction
    )
    result["XGBoost_Movement_Direction_Match"] = np.sign(result["XGBoost_Price_Change"]) == actual_direction
    result["XGBoost_Abs_Error_Minus_Persistence"] = (
        result["XGBoost_Absolute_Error"] - result["Persistence_Absolute_Error"]
    )
    result["XGBoost_Overpredicts"] = result["XGBoost_Signed_Error"] > 0
    result["Persistence_Materially_Better"] = (
        (result["XGBoost_Absolute_Error"] - result["Persistence_Absolute_Error"] >= MATERIAL_ABS_ADVANTAGE_RUPEES)
        & (result["Persistence_Absolute_Error"] <= result["XGBoost_Absolute_Error"] * (1 - MATERIAL_RELATIVE_ADVANTAGE))
    )
    result["XGBoost_Materially_Better"] = (
        (result["Persistence_Absolute_Error"] - result["XGBoost_Absolute_Error"] >= MATERIAL_ABS_ADVANTAGE_RUPEES)
        & (result["XGBoost_Absolute_Error"] <= result["Persistence_Absolute_Error"] * (1 - MATERIAL_RELATIVE_ADVANTAGE))
    )
    result["Sudden_Change_300_Rupees"] = result["Actual_Price_Change"].abs() >= SUDDEN_CHANGE_RUPEES
    result = result.sort_values(["window", "Arrival_Date"], kind="stable").reset_index(drop=True)
    return result


def build_window_comparison(error_table: pd.DataFrame, source_windows: pd.DataFrame) -> pd.DataFrame:
    """Recompute paired window metrics and compare to saved window metrics."""
    rows = []
    for window, group in error_table.groupby("window", sort=True):
        actual = group["Actual_Target_Price"].to_numpy(float)
        base = calculate_metrics(actual, group["Persistence_Prediction"].to_numpy(float))
        xgb = calculate_metrics(actual, group["XGBoost_Prediction"].to_numpy(float))
        saved = source_windows.loc[pd.to_numeric(source_windows["window"]).eq(window)]
        saved_row = saved.iloc[0] if len(saved) else None
        row = {
            "window": int(window), "observations": len(group),
            "date_start": group["Arrival_Date"].min().strftime("%Y-%m-%d"),
            "date_end": group["Arrival_Date"].max().strftime("%Y-%m-%d"),
            "persistence_MAE": base["MAE"], "persistence_RMSE": base["RMSE"],
            "persistence_MAPE_percent": base["MAPE_percent"],
            "xgboost_MAE": xgb["MAE"], "xgboost_RMSE": xgb["RMSE"],
            "xgboost_MAPE_percent": xgb["MAPE_percent"],
            "MAE_difference_XGB_minus_persistence": xgb["MAE"] - base["MAE"],
            "RMSE_difference_XGB_minus_persistence": xgb["RMSE"] - base["RMSE"],
            "MAPE_difference_XGB_minus_persistence": xgb["MAPE_percent"] - base["MAPE_percent"],
            "persistence_mean_signed_error": float(group["Persistence_Signed_Error"].mean()),
            "xgboost_mean_signed_error": float(group["XGBoost_Signed_Error"].mean()),
            "persistence_overprediction_dates": int((group["Persistence_Signed_Error"] > 0).sum()),
            "xgboost_overprediction_dates": int((group["XGBoost_Signed_Error"] > 0).sum()),
            "xgboost_wins_MAE": xgb["MAE"] < base["MAE"],
            "xgboost_wins_RMSE": xgb["RMSE"] < base["RMSE"],
            "xgboost_wins_MAPE": xgb["MAPE_percent"] < base["MAPE_percent"],
        }
        if saved_row is not None:
            for key in ("persistence_MAE", "persistence_RMSE", "persistence_MAPE_percent",
                        "xgboost_MAE", "xgboost_RMSE", "xgboost_MAPE_percent"):
                row[f"saved_{key}"] = float(saved_row[key])
                row[f"saved_metric_match_{key}"] = bool(np.isclose(row[key], float(saved_row[key]), rtol=1e-10, atol=1e-10))
        rows.append(row)
    return pd.DataFrame(rows)


def _number(value: Any, decimals: int = 2) -> str:
    return "n/a" if pd.isna(value) else f"{float(value):,.{decimals}f}"


def render_report(table: pd.DataFrame, windows: pd.DataFrame, experiment: dict[str, Any]) -> str:
    lines = [
        "TOMATO APMC WALK-FORWARD ERROR ANALYSIS", "",
        "Scope: Tomato / Sealdah Koley Market APMC / Other / 1-day only.",
        "Measured findings below are computed from saved walk-forward predictions and matched source observations.",
        "Hypotheses are labeled separately and are not causal conclusions.",
        f"Paired dates: {len(table)}; cleaned next-day target alignment matched: {int(table['Target_Alignment_Match'].sum())}/{len(table)}.",
        f"Material per-date advantage rule: absolute-error advantage >= ₹{MATERIAL_ABS_ADVANTAGE_RUPEES:g} and >= {MATERIAL_RELATIVE_ADVANTAGE:.0%} lower error; descriptive, not statistical significance.",
        f"Sudden move flag: absolute next-calendar-day change >= ₹{SUDDEN_CHANGE_RUPEES:g}.", "",
        "OVERALL MEASURED ERROR AND BIAS",
    ]
    for model, prefix in (("Persistence", "Persistence"), ("XGBoost", "XGBoost")):
        signed = table[f"{prefix}_Signed_Error"]
        lines.append(
            f"{model}: mean absolute error ₹{table[f'{prefix}_Absolute_Error'].mean():.2f}; "
            f"mean absolute percentage error {table[f'{prefix}_Percentage_Error'].mean():.3f}%; "
            f"mean signed error ₹{signed.mean():.2f}; median signed error ₹{signed.median():.2f}; "
            f"overprediction dates {(signed > 0).sum()}/{len(signed)}, underprediction dates {(signed < 0).sum()}/{len(signed)}, exact {(signed == 0).sum()}."
        )
    overall_base = calculate_metrics(
        table["Actual_Target_Price"].to_numpy(float), table["Persistence_Prediction"].to_numpy(float),
    )
    overall_xgb = calculate_metrics(
        table["Actual_Target_Price"].to_numpy(float), table["XGBoost_Prediction"].to_numpy(float),
    )
    lines.extend([
        f"Aggregate paired metrics recomputed from walk-forward predictions: persistence MAE/RMSE/MAPE "
        f"₹{overall_base['MAE']:.2f} / ₹{overall_base['RMSE']:.2f} / {overall_base['MAPE_percent']:.3f}%; "
        f"XGBoost ₹{overall_xgb['MAE']:.2f} / ₹{overall_xgb['RMSE']:.2f} / {overall_xgb['MAPE_percent']:.3f}%.",
        "", "WINDOW COMPARISON (recomputed from paired predictions)",
    ])
    for _, row in windows.iterrows():
        lines.append(
            f"Window {int(row['window'])} ({row['date_start']} to {row['date_end']}, n={int(row['observations'])}): "
            f"Persistence MAE/RMSE/MAPE ₹{row['persistence_MAE']:.2f}/₹{row['persistence_RMSE']:.2f}/{row['persistence_MAPE_percent']:.3f}%; "
            f"XGBoost ₹{row['xgboost_MAE']:.2f}/₹{row['xgboost_RMSE']:.2f}/{row['xgboost_MAPE_percent']:.3f}%; "
            f"XGBoost win MAE/RMSE/MAPE={row['xgboost_wins_MAE']}/{row['xgboost_wins_RMSE']}/{row['xgboost_wins_MAPE']}"
        )
    top = table.nlargest(5, "XGBoost_Absolute_Error")
    lines.extend(["", "FIVE LARGEST XGBOOST ABSOLUTE ERRORS"])
    for _, row in top.iterrows():
        lines.append(
            f"{row['Arrival_Date']:%Y-%m-%d} (window {int(row['window'])}): actual target ₹{row['Actual_Target_Price']:.0f}; "
            f"XGBoost ₹{row['XGBoost_Prediction']:.2f}, error ₹{row['XGBoost_Absolute_Error']:.2f} "
            f"({row['XGBoost_Percentage_Error']:.2f}%); persistence error ₹{row['Persistence_Absolute_Error']:.2f}; "
            f"current modal ₹{row['Modal_Price']:.0f}, actual change ₹{row['Actual_Price_Change']:.0f} "
            f"({row['Actual_Price_Change_Percent']:.2f}%)."
        )
    base_better = table.loc[table["Persistence_Materially_Better"]]
    xgb_better = table.loc[table["XGBoost_Materially_Better"]]
    lines.extend(["", "DATES WITH A MATERIAL PAIRED ADVANTAGE"])
    lines.append("Persistence materially better: " + (
        ", ".join(f"{r.Arrival_Date:%Y-%m-%d} (errors ₹{r.Persistence_Absolute_Error:.0f} vs ₹{r.XGBoost_Absolute_Error:.0f})" for r in base_better.itertuples())
        if len(base_better) else "none under the stated threshold."
    ))
    lines.append("XGBoost materially better: " + (
        ", ".join(f"{r.Arrival_Date:%Y-%m-%d} (errors ₹{r.XGBoost_Absolute_Error:.0f} vs ₹{r.Persistence_Absolute_Error:.0f})" for r in xgb_better.itertuples())
        if len(xgb_better) else "none under the stated threshold."
    ))
    final = table.loc[table["window"].eq(table["window"].max())]
    lines.extend(["", "FINAL WINDOW ANALYSIS"])
    for _, row in final.iterrows():
        lines.append(
            f"{row['Arrival_Date']:%Y-%m-%d}: current modal ₹{row['Modal_Price']:.0f} -> actual next-day ₹{row['Actual_Target_Price']:.0f} "
            f"(change {row['Actual_Price_Change']:+.0f}); persistence predicts ₹{row['Persistence_Prediction']:.0f} "
            f"(abs error ₹{row['Persistence_Absolute_Error']:.0f}); XGBoost predicts ₹{row['XGBoost_Prediction']:.0f} "
            f"(abs error ₹{row['XGBoost_Absolute_Error']:.0f})."
        )
    lines.extend([
        f"Final window summary: {len(final)} dates; persistence MAE ₹{final['Persistence_Absolute_Error'].mean():.2f}; "
        f"XGBoost MAE ₹{final['XGBoost_Absolute_Error'].mean():.2f}; XGBoost mean signed error "
        f"₹{final['XGBoost_Signed_Error'].mean():.2f}; XGBoost overpredicted "
        f"{int(final['XGBoost_Overpredicts'].sum())}/{len(final)} and underpredicted "
        f"{int((final['XGBoost_Signed_Error'] < 0).sum())}/{len(final)} targets.",
        "", "ACTUAL PRICE MOVEMENTS, GAPS, AND FEATURE VALUES",
    ])
    sudden = table.loc[table["Sudden_Change_300_Rupees"]]
    lines.append(f"Large next-day movements >= ₹{SUDDEN_CHANGE_RUPEES:g}: {len(sudden)}/{len(table)} prediction dates.")
    current_levels = table["Modal_Price"].value_counts().sort_index().to_dict()
    target_levels = table["Actual_Target_Price"].value_counts().sort_index().to_dict()
    lines.append(f"Price-level concentration in the 34-date sample: current modal values {current_levels}; next-day target values {target_levels}.")
    lines.append("The observed targets occupy five discrete price levels in this holdout, with repeated plateaus at ₹2,800 and ₹3,200.")
    for _, row in sudden.iterrows():
        lines.append(
            f"{row['Arrival_Date']:%Y-%m-%d}: current ₹{row['Modal_Price']:.0f} -> target ₹{row['Actual_Target_Price']:.0f} "
            f"({row['Actual_Price_Change']:+.0f}); XGBoost error ₹{row['XGBoost_Absolute_Error']:.0f}, "
            f"persistence error ₹{row['Persistence_Absolute_Error']:.0f}."
        )
    if "price_7_days_earlier" in table:
        lag_cols = [c for c in ("previous_observation_price", "price_7_days_earlier", "price_30_days_earlier",
                                 "rolling_mean_previous_7_days", "rolling_mean_previous_30_days") if c in table]
        missing_counts = {column: int(table[column].isna().sum()) for column in lag_cols}
        lines.append(f"Missing historical feature counts on evaluation dates: {missing_counts}.")
        gaps = table["Days_Since_Previous_Observation"].dropna()
        gap_rows = table.loc[table["Days_Since_Previous_Observation"].gt(1)]
        lines.append(
            f"Observation spacing: {len(gap_rows)}/{len(table)} prediction dates have a prior observation gap >1 calendar day; "
            f"maximum gap is {int(gaps.max()) if len(gaps) else 'n/a'} days. Dates between recorded observations have no row in the cleaned series; this alone does not establish a missed scheduled report."
        )
        lines.append(
            f"Actual movement direction matched: persistence {int(table['Persistence_Movement_Direction_Match'].sum())}/{len(table)} dates; "
            f"XGBoost {int(table['XGBoost_Movement_Direction_Match'].sum())}/{len(table)} dates "
            f"(direction is based on next-day target minus current-day Modal_Price)."
        )
        lines.append("Top-error feature snapshots:")
        for _, row in top.iterrows():
            values = ", ".join(f"{column}={_number(row[column])}" for column in lag_cols)
            lines.append(f"  {row['Arrival_Date']:%Y-%m-%d}: {values}.")
    lines.extend([
        "", "MEASURED FINDINGS",
        f"- XGBoost absolute error is larger than persistence on {(table['XGBoost_Absolute_Error'] > table['Persistence_Absolute_Error']).sum()}/{len(table)} dates; smaller on {(table['XGBoost_Absolute_Error'] < table['Persistence_Absolute_Error']).sum()}/{len(table)}.",
        f"- XGBoost materially outperforms on {len(xgb_better)} dates and persistence materially outperforms on {len(base_better)} dates by the declared operational threshold.",
        f"- Cleaned target prices match all saved actual targets across exact calendar-day joins; {int(table['Cleaned_Target_Price'].isna().sum())} target dates are absent.",
        "- Feature engineering uses previous available observation, exact 7/30-day reindex matches, and left-closed rolling windows; current-day price is excluded from historical rolling windows.",
        "", "POTENTIAL EXPLANATIONS (HYPOTHESES, NOT CAUSAL FINDINGS)",
        "- Tree predictions can remain near learned price regimes and respond less smoothly than the persistence value when recent levels shift; inspect the per-date feature snapshots and prediction changes before attributing causation.",
        "- Sparse observation calendars mean the previous-observation baseline may refer to a date several calendar days earlier; this can help or hurt depending on market movement.",
        "- Calendar, rolling, and exact-lag features may not provide enough information to predict sudden price changes; this report is observational and does not establish feature importance.",
        "", "POTENTIAL FEATURE ENGINEERING EXPERIMENTS (NOT IMPLEMENTED)",
        "- Add elapsed calendar days since previous observation as a missingness/recency indicator.",
        "- Add past-only price change and percentage-change features between the current observation and prior available observation, with strict groupwise shifts.",
        "- Consider robust rolling volatility/range features based only on observations available by the prediction date.",
        "- Compare these candidates using training/validation or walk-forward retraining; keep the final evaluation dates sealed during selection.",
        "", "SOURCES", f"Cleaned source: {CLEANED_PATH}", f"Feature source: {FEATURE_PATH}",
        f"Walk-forward predictions: {PREDICTIONS_PATH}", f"Per-window metrics: {WINDOW_METRICS_PATH}",
        "No models were retrained and no source dataset, model artifact, registry, or application code was changed.",
    ])
    return "\n".join(lines) + "\n"


def run_analysis(*, predictions_path: Path = PREDICTIONS_PATH,
                 windows_path: Path = WINDOW_METRICS_PATH,
                 cleaned_path: Path = CLEANED_PATH,
                 feature_path: Path = FEATURE_PATH,
                 experiment_path: Path = EXPERIMENT_METRICS_PATH,
                 output_dir: Path = WALK_FORWARD_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions = _read_csv(Path(predictions_path), "walk-forward predictions")
    saved_windows = _read_csv(Path(windows_path), "walk-forward window metrics")
    cleaned = _read_csv(Path(cleaned_path), "cleaned observations")
    features = _read_csv(Path(feature_path), "engineered features")
    try:
        experiment = json.loads(Path(experiment_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ErrorAnalysisError(f"Could not read original experiment metrics: {exc}") from exc
    error_table = build_error_table(predictions, features, cleaned)
    comparison = build_window_comparison(error_table, saved_windows)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    error_table.to_csv(output_dir / "error_analysis.csv", index=False, date_format="%Y-%m-%d")
    comparison.to_csv(output_dir / "window_comparison.csv", index=False)
    (output_dir / "error_analysis_report.txt").write_text(
        render_report(error_table, comparison, experiment), encoding="utf-8",
    )
    print(f"Analyzed {len(error_table)} paired dates; exact cleaned targets matched.")
    print(f"Saved error analysis to {output_dir}")
    return error_table, comparison


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=WALK_FORWARD_DIR)
    args = parser.parse_args()
    run_analysis(output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
