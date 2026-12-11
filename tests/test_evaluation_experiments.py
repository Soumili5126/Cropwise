"""Tests for validation-only model experiments and pre-test walk-forward folds."""

import numpy as np
import pandas as pd

from ml_engine.evaluation import experiments


def test_recency_weights_give_newer_rows_more_weight_and_are_normalized():
    dates = pd.date_range("2024-01-01", periods=40)
    weights = experiments.make_recency_weights(dates, half_life_days=10)

    assert np.isclose(weights.mean(), 1.0)
    assert weights[-1] > weights[0]
    assert np.isclose(weights[-1] / weights[-11], 2.0)


def test_recency_weights_reject_invalid_inputs():
    for bad_half_life in (0, -1):
        try:
            experiments.make_recency_weights(["2024-01-01"], bad_half_life)
        except ValueError as error:
            assert "positive" in str(error)
        else:
            raise AssertionError("non-positive half-life should be rejected")


def test_feature_encoding_aligns_unseen_market_and_variety_categories():
    train = pd.DataFrame({"Market": ["Market A"], "Variety": ["Red"], "Modal_Price": [10]})
    validation = pd.DataFrame({"Market": ["Market B"], "Variety": ["Yellow"], "Modal_Price": [20]})

    train_x, validation_x = experiments.encode_feature_splits(
        train, validation, ["Market", "Variety", "Modal_Price"]
    )

    assert train_x.columns.tolist() == validation_x.columns.tolist()
    assert validation_x.filter(like="Market_").sum(axis=1).iloc[0] == 0
    assert validation_x.filter(like="Variety_").sum(axis=1).iloc[0] == 0


class _MeanRegressor:
    def fit(self, features, target, sample_weight=None, verbose=False):
        self.mean = float(np.mean(target))
        return self

    def predict(self, features):
        return np.repeat(self.mean, len(features))


def test_walk_forward_uses_expanding_pretest_windows_with_horizon_embargo(monkeypatch):
    dates = pd.date_range("2020-01-01", periods=360)
    final_test_start = dates[330]
    rows = pd.DataFrame({
        "Arrival_Date": dates,
        "Market": "Market A",
        "Variety": "Red",
        "Modal_Price": np.arange(len(dates), dtype=float) + 100,
        "previous_observation_price": np.arange(len(dates), dtype=float) + 99,
        "price_7_days_earlier": np.arange(len(dates), dtype=float) + 92,
        "target_price_7_days": np.arange(len(dates), dtype=float) + 107,
        "Min_Price": np.arange(len(dates), dtype=float) + 95,
        "Max_Price": np.arange(len(dates), dtype=float) + 105,
        "Source_Record_Count": 1,
        "year": dates.year,
        "month": dates.month,
        "day": dates.day,
        "day_of_week": dates.day_of_week,
        "day_of_year": dates.day_of_year,
        "is_weekend": dates.day_of_week >= 5,
        "price_30_days_earlier": np.arange(len(dates), dtype=float) + 70,
        "rolling_mean_previous_30_days": np.arange(len(dates), dtype=float) + 80,
        "rolling_mean_previous_7_days": np.arange(len(dates), dtype=float) + 90,
    })
    manifest = {
        "readiness_split_boundaries": {"test_start": final_test_start.strftime("%Y-%m-%d")},
        "xgboost_parameters": {"n_estimators": 2, "max_depth": 2, "learning_rate": 0.1},
    }
    monkeypatch.setattr(experiments, "_fit_xgb", lambda *args, **kwargs: _MeanRegressor().fit(args[0], args[1]))

    folds = experiments._walk_forward("potato", 7, rows, manifest, "target_price_7_days", 365)

    evaluated = [fold for fold in folds if fold["status"] == "evaluated"]
    assert len(evaluated) == 3
    for fold in evaluated:
        assert fold["all_validation_dates_before_final_test"]
        assert pd.Timestamp(fold["train_end"]) + pd.Timedelta(7, unit="D") < pd.Timestamp(fold["validation_start"])
        assert pd.Timestamp(fold["validation_end"]) < final_test_start
        assert pd.Timestamp(fold["validation_end"]) + pd.Timedelta(7, unit="D") < final_test_start
        assert fold["validation_rows_common_models"] >= 30
        assert {metric["model"] for metric in fold["metrics"]} == {
            "persistence_baseline", "seasonal_naive_exact_7_days_earlier",
            "standard_xgboost", "recency_weighted_xgboost",
        }


def test_walk_forward_rejects_final_test_dates_even_when_present_in_input(monkeypatch):
    dates = pd.date_range("2021-01-01", periods=150)
    boundary = dates[80]
    frame = pd.DataFrame({"Arrival_Date": dates})
    manifest = {"readiness_split_boundaries": {"test_start": boundary.strftime("%Y-%m-%d")}}

    result = experiments._walk_forward("potato", 1, frame, manifest, "target_price_1_day", 365)

    assert result == [{"status": "skipped", "reason": "Fewer than 100 pre-test dates"}]
