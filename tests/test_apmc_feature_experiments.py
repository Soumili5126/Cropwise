import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from ml_engine.evaluation.apmc_feature_experiments import (
    CANDIDATE_DEFINITIONS, add_candidate_features, run_feature_experiments,
)
from ml_engine.features.engineer_features import engineer_features


class MeanRegressor:
    def __init__(self, **kwargs):
        self.params = kwargs

    def fit(self, features, target, verbose=False):
        self.mean = float(np.mean(target))
        return self

    def predict(self, features):
        return np.repeat(self.mean, len(features))


def _raw_rows(days=226, tail=64):
    rows = []
    for index in range(days):
        current = date(2025, 11, 2) + timedelta(days=index)
        rows.append({
            "Arrival_Date": current.isoformat(), "Commodity": "Tomato",
            "Market": "Sealdah Koley Market APMC", "Variety": "Other",
            "Min_Price": 95 + index, "Modal_Price": 100 + (index % 9) * 100,
            "Max_Price": 105 + (index % 9) * 100, "Source_Record_Count": 1,
        })
    for index in range(tail):
        current = date(2027, 1, 1) + timedelta(days=3 * index)
        rows.append({
            "Arrival_Date": current.isoformat(), "Commodity": "Tomato",
            "Market": "Sealdah Koley Market APMC", "Variety": "Other",
            "Min_Price": 200, "Modal_Price": 210 + index, "Max_Price": 220 + index,
            "Source_Record_Count": 1,
        })
    return pd.DataFrame(rows)


def test_candidate_features_are_grouped_past_only_and_do_not_depend_on_future_prices():
    rows = pd.DataFrame([
        {"Arrival_Date": (date(2026, 1, 1) + timedelta(days=i)).isoformat(),
         "Commodity": "Tomato", "Market": market, "Variety": "Other", "Modal_Price": price}
        for market, prices in (("Market APMC", [10, 10, 12, 14, 14, 14]), ("Market", [100, 101, 102, 103, 104, 105]))
        for i, price in enumerate(prices)
    ])
    generated = add_candidate_features(rows)
    date_to_check = pd.Timestamp("2026-01-04")
    selected = generated.loc[generated["Market"].eq("Market APMC") & generated["Arrival_Date"].eq(date_to_check)].iloc[0]
    assert selected["recent_price_change"] == 2
    assert selected["rolling_mean_previous_3_observations"] == pytest.approx(32 / 3)
    assert selected["momentum_3_observations"] == 4
    assert selected["consecutive_repeated_price_count"] == 1
    assert selected["calendar_days_since_previous_observation"] == 1

    changed = rows.copy()
    changed.loc[(changed["Market"].eq("Market APMC")) & (pd.to_datetime(changed["Arrival_Date"]) > date_to_check), "Modal_Price"] = 9999
    regenerated = add_candidate_features(changed)
    feature_cols = [column for family in CANDIDATE_DEFINITIONS.values() for column in family]
    before = generated.loc[generated["Arrival_Date"].le(date_to_check), feature_cols].reset_index(drop=True)
    after = regenerated.loc[regenerated["Arrival_Date"].le(date_to_check), feature_cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(before, after)


def test_feature_experiment_writes_validation_and_walk_forward_outputs_without_test_rows(tmp_path):
    feature_dir = tmp_path / "features"
    feature_dir.mkdir()
    engineered = engineer_features(_raw_rows())
    engineered.to_csv(feature_dir / "mandi_prices_tomato_features.csv", index=False)
    parent_path = tmp_path / "parent.json"
    parent_path.write_text(json.dumps({
        "crop": "tomato", "commodity": "Tomato", "market": "Sealdah Koley Market APMC",
        "variety": "Other", "horizon_days": 1,
        "selected_parameters": {"n_estimators": 2, "max_depth": 1, "learning_rate": 0.1},
    }), encoding="utf-8")
    output_dir = tmp_path / "feature_experiments"

    result = run_feature_experiments(
        features_dir=feature_dir, experiment_metrics_path=parent_path,
        output_dir=output_dir, model_factory=MeanRegressor,
    )

    comparison = result["comparison"]
    assert comparison["feature_experiment"].nunique() == 11
    assert set(comparison["evaluation_type"]) == {"validation", "walk_forward", "walk_forward_aggregate"}
    predictions = pd.read_csv(output_dir / "combined_out_of_sample_predictions.csv")
    assert not predictions["Arrival_Date"].astype(str).str.startswith("2026-10").any()
    assert set(predictions["evaluation_type"]) == {"validation", "walk_forward"}
    assert (output_dir / "feature_availability_report.txt").is_file()
    assert (output_dir / "per_window_metrics.csv").is_file()
    assert (output_dir / "final_experiment_report.txt").is_file()
    assert result["metadata"]["final_test_period_used"] is False
