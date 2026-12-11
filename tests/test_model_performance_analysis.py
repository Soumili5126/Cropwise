"""Tests for saved-model performance analysis helpers."""

import numpy as np
import pandas as pd

from ml_engine.evaluation.analyze_model_performance import (
    _metrics_section,
    percentage_change,
    residual_summary,
    verify_previous_observation_baseline,
)


def test_percentage_change_marks_improvement_and_deterioration():
    assert percentage_change(100, 80, lower_is_better=True) == 20
    assert percentage_change(100, 120, lower_is_better=True) == -20
    assert np.isclose(percentage_change(0.5, 0.6, lower_is_better=False), 20)


def test_residual_summary_uses_prediction_minus_actual():
    summary = residual_summary([10, 20, 30], [12, 18, 30])
    assert np.isclose(summary["mean_error_prediction_minus_actual"], 0)
    assert summary["median_absolute_error"] == 2
    assert summary["p90_absolute_error"] == 2


def test_metrics_compare_models_on_identical_prediction_rows():
    rows = pd.DataFrame({
        "split": ["test", "test", "test"],
        "actual": [100, 200, 300],
        "baseline_prediction": [100, 190, 300],
        "xgboost_prediction": [110, 180, 300],
    })
    result = _metrics_section(rows, "test")
    assert result["row_count"] == 3
    assert result["baseline"]["MAE"] == 10 / 3
    assert result["xgboost"]["MAE"] == 10
    assert result["xgboost_percent_improvement_over_baseline"]["MAE"] < 0


def test_previous_observation_baseline_matches_prior_available_modal_price():
    source = pd.DataFrame({
        "Arrival_Date": pd.to_datetime(["2025-01-01", "2025-01-04", "2025-01-08"]),
        "Commodity": ["Potato"] * 3, "Market": ["A"] * 3, "Variety": ["Jyoti"] * 3,
        "Modal_Price": [10, 40, 80],
    })
    prepared = pd.DataFrame({
        "Arrival_Date": pd.to_datetime(["2025-01-04", "2025-01-08"]),
        "Commodity": ["Potato"] * 2, "Market": ["A"] * 2, "Variety": ["Jyoti"] * 2,
        "previous_observation_price": [10, 40],
    })
    assert verify_previous_observation_baseline(prepared, source) == {"checked_rows": 2, "mismatches": 0}
    prepared.loc[0, "previous_observation_price"] = 99
    assert verify_previous_observation_baseline(prepared, source)["mismatches"] == 1
