from datetime import date, timedelta

import pandas as pd
import pytest

from ml_engine.evaluation.analyze_apmc_walk_forward_errors import (
    ErrorAnalysisError, build_error_table, build_window_comparison,
)


def _inputs():
    days = [date(2026, 1, 1) + timedelta(days=i) for i in range(3)]
    keys = {"Commodity": "Tomato", "Market": "Sealdah Koley Market APMC", "Variety": "Other"}
    predictions = pd.DataFrame([
        {"window": 1, "Arrival_Date": days[0], **keys, "Actual_Target_Price": 120,
         "Persistence_Prediction": 98, "XGBoost_Prediction": 105},
        {"window": 1, "Arrival_Date": days[1], **keys, "Actual_Target_Price": 130,
         "Persistence_Prediction": 120, "XGBoost_Prediction": 140},
    ])
    cleaned = pd.DataFrame([
        {"Arrival_Date": day, **keys, "Modal_Price": price}
        for day, price in zip(days, [100, 120, 130])
    ])
    features = cleaned.copy()
    features["previous_observation_price"] = [float("nan"), 100, 120]
    features["price_7_days_earlier"] = float("nan")
    features["price_30_days_earlier"] = float("nan")
    features["rolling_mean_previous_7_days"] = [float("nan"), 100, 110]
    features["rolling_mean_previous_30_days"] = [float("nan"), 100, 110]
    features["Min_Price"] = [95, 115, 125]
    features["Max_Price"] = [105, 125, 135]
    features["Source_Record_Count"] = 1
    return predictions, features, cleaned


def test_error_analysis_pairs_exact_next_day_prices_and_calculates_errors():
    predictions, features, cleaned = _inputs()
    result = build_error_table(predictions, features, cleaned)

    first = result.iloc[0]
    assert first["Target_Alignment_Match"]
    assert first["Persistence_Absolute_Error"] == 22
    assert first["Persistence_Percentage_Error"] == pytest.approx(22 / 120 * 100)
    assert first["XGBoost_Absolute_Error"] == 15
    assert first["XGBoost_Signed_Error"] == -15
    assert first["Actual_Price_Change"] == 20
    assert not bool(first["XGBoost_Materially_Better"])
    assert result["Days_Since_Previous_Observation"].iloc[1] == 1


def test_error_analysis_rejects_unmatched_cleaned_target_dates():
    predictions, features, cleaned = _inputs()
    cleaned = cleaned.loc[cleaned["Arrival_Date"].ne(date(2026, 1, 2))]
    with pytest.raises(ErrorAnalysisError, match="exact cleaned next-day prices"):
        build_error_table(predictions, features, cleaned)


def test_window_comparison_recomputes_paired_metrics():
    predictions, features, cleaned = _inputs()
    errors = build_error_table(predictions, features, cleaned)
    saved = pd.DataFrame({"window": pd.Series(dtype=int)})
    summary = build_window_comparison(errors, saved).iloc[0]
    assert summary["observations"] == 2
    assert summary["persistence_MAE"] == 16
    assert summary["xgboost_MAE"] == 12.5
