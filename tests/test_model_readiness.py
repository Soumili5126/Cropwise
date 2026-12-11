"""Tests for final pre-training readiness checks."""

import pandas as pd

from ml_engine.dataset_preparation.prepare_training_data import build_training_dataset
from ml_engine.dataset_preparation.validate_model_readiness import (
    assign_chronological_splits,
    audit_dataset,
    validate_historical_features,
)
from ml_engine.features.engineer_features import engineer_features


def prepared_data(horizon):
    dates = pd.date_range("2025-01-01", periods=140)
    rows = []
    for market, variety, offset in (("Market A", "Jyoti", 0), ("Market A", "Other", 100),
                                    ("Market B", "Jyoti", 200)):
        for index, date in enumerate(dates):
            price = 100 + offset + index
            rows.append({
                "Arrival_Date": date, "Commodity": "Potato", "Market": market,
                "Variety": variety, "Min_Price": price - 5, "Modal_Price": price,
                "Max_Price": price + 5, "Source_Record_Count": 1,
            })
    feature_data = engineer_features(pd.DataFrame(rows))
    prepared, _ = build_training_dataset(feature_data, horizon)
    return prepared


def test_split_boundaries_keep_same_dates_together_and_ordered():
    frame = prepared_data(1)
    assignment, details = assign_chronological_splits(frame, 1)
    assert details["same_date_single_split"]
    for _, group in pd.DataFrame({"date": frame.Arrival_Date, "split": assignment}).groupby("date"):
        assert group.split.nunique() == 1
    assert details["train"]["end"] < details["validation"]["start"]
    assert details["validation"]["end"] < details["test"]["start"]


def test_horizon_embargo_for_one_and_seven_day_targets():
    for horizon in (1, 7):
        frame = prepared_data(horizon)
        assignment, details = assign_chronological_splits(frame, horizon)
        train_dates = pd.to_datetime(frame.loc[assignment.eq("train"), "Arrival_Date"])
        validation_dates = pd.to_datetime(frame.loc[assignment.eq("validation"), "Arrival_Date"])
        assert (train_dates + pd.Timedelta(horizon, unit="D") < details["validation_boundary"]).all()
        assert (validation_dates + pd.Timedelta(horizon, unit="D") < details["test_boundary"]).all()
        assert details["purged_train"] > 0


def test_historical_features_recompute_without_future_leakage():
    frame = prepared_data(7)
    mismatches = validate_historical_features(frame)
    assert all(count == 0 for count in mismatches.values())
    # Changing a future day's price cannot affect an earlier row's past-only features.
    raw = pd.DataFrame([
        {"Arrival_Date": "2025-02-01", "Commodity": "Potato", "Market": "A", "Variety": "V",
         "Min_Price": 8, "Modal_Price": 10, "Max_Price": 12, "Source_Record_Count": 1},
        {"Arrival_Date": "2025-02-02", "Commodity": "Potato", "Market": "A", "Variety": "V",
         "Min_Price": 18, "Modal_Price": 20, "Max_Price": 22, "Source_Record_Count": 1},
    ])
    original = engineer_features(raw)
    changed_raw = raw.copy()
    changed_raw.loc[changed_raw.Arrival_Date == "2025-02-02", "Modal_Price"] = 9999
    changed = engineer_features(changed_raw)
    hist = ["previous_observation_price", "price_7_days_earlier", "price_30_days_earlier",
            "rolling_mean_previous_7_days", "rolling_mean_previous_30_days"]
    pd.testing.assert_series_equal(original.loc[0, hist], changed.loc[0, hist])


def test_audit_excludes_label_columns_and_flags_future_inputs():
    frame = prepared_data(1)
    findings, _ = audit_dataset(frame, "potato", 1)
    assert findings["target_in_inputs"] is False
    assert findings["target"] in findings["target_columns"]
    assert findings["suspicious_future_columns"] == []
    frame["future_market_price"] = 123
    findings, _ = audit_dataset(frame, "potato", 1)
    assert "future_market_price" in findings["suspicious_future_columns"]


def test_readiness_report_checks_target_alignment_and_observes_combinations():
    frame = prepared_data(7)
    findings, report = audit_dataset(frame, "potato", 7)
    assert findings["target_alignment_mismatches"] == 0
    assert findings["date_split_violations"] == 0
    assert set(findings["combination_counts"]) == {"train", "validation", "test"}
    assert "Market A / Jyoti" in report
    assert "Extreme observations" in report
