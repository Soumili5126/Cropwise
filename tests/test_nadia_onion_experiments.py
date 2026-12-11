import numpy as np
import pandas as pd
import pytest

from ml_engine.agriculture.nadia_onion_experiments import (
    calculate_metrics, evaluate_series, prepare_exact_series,
)


def source(n=500, market="Nadia APMC", variety="Nasik"):
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    prices = np.asarray([100 + (i % 9) * 3 + i * 0.1 for i in range(n)])
    return pd.DataFrame({"Arrival_Date": dates.strftime("%d/%m/%Y"), "Market": market, "Variety": variety,
                         "Min_Price": prices - 2, "Modal_Price": prices, "Max_Price": prices + 2})


class MeanModel:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fit(self, x, y, verbose=False):
        self.value = float(np.mean(y))

    def predict(self, x):
        return np.full(len(x), self.value)


def test_exact_market_variety_isolation_and_conflict_exclusion():
    frame = pd.concat([source(12), source(12, market="Nadia", variety="Local")], ignore_index=True)
    conflict = source(1).assign(Modal_Price=500)
    frame = pd.concat([frame, conflict], ignore_index=True)
    prepared = prepare_exact_series(frame, "Nadia APMC", "Nasik", 1)
    assert set(prepared.Market) == {"Nadia APMC"}
    assert set(prepared.Variety) == {"Nasik"}
    assert "2020-01-01" not in set(prepared.Arrival_Date.dt.strftime("%Y-%m-%d"))
    assert len(prepared) == 10


def test_exact_target_alignment_and_intermitent_calendar_observations():
    frame = source(10).drop(index=[2, 5])
    one_day = prepare_exact_series(frame, "Nadia APMC", "Nasik", 1)
    seven_day = prepare_exact_series(frame, "Nadia APMC", "Nasik", 7)
    assert (one_day.target_date - one_day.Arrival_Date).dt.days.eq(1).all()
    assert (seven_day.target_date - seven_day.Arrival_Date).dt.days.eq(7).all()
    assert 2 in set(one_day.calendar_days_since_previous.dropna())
    assert "2020-01-02" not in set(one_day.Arrival_Date.dt.strftime("%Y-%m-%d"))


def test_features_use_only_issue_and_prior_observations():
    prepared = prepare_exact_series(source(20), "Nadia APMC", "Nasik", 1)
    # Current modal is persistence; prior lags/rolling values do not read the target.
    row = prepared.loc[prepared.Arrival_Date.eq(pd.Timestamp("2020-01-10"))].iloc[0]
    assert row.current_price == row.Modal_Price
    assert row.previous_price_1 == prepared.loc[prepared.Arrival_Date.eq(pd.Timestamp("2020-01-09")), "Modal_Price"].iloc[0]
    assert row.mean_last_3_observations == pytest.approx(prepared.loc[prepared.Arrival_Date.between("2020-01-08", "2020-01-10"), "Modal_Price"].mean())


def test_metrics_report_bias_direction_and_zero_safe_mape():
    result = calculate_metrics(np.array([0, 10, 20]), np.array([1, 12, 18]))
    assert result["MAE"] == pytest.approx(5 / 3)
    assert result["overprediction_count"] == 2
    assert result["underprediction_count"] == 1
    assert result["mape_denominator_excluded_zero_count"] == 1
    assert result["MAPE_percent"] == pytest.approx(15)


def test_walk_forward_reproducible_chronological_and_horizon_embargoed():
    pairs = prepare_exact_series(source(600), "Nadia APMC", "Nasik", 7)
    first = evaluate_series(pairs, 7, model_factory=MeanModel)
    second = evaluate_series(pairs, 7, model_factory=MeanModel)
    assert first["status"] == "evaluated"
    assert first["walk_forward_dates"] == second["walk_forward_dates"]
    assert first["aggregate_metrics_same_dates"] == second["aggregate_metrics_same_dates"]
    windows = [r for r in first["walk_forward_windows"] if r["model"] == "xgboost"]
    assert len(windows) == 3
    assert all(w["embargo_verified"] and w["training_latest_target"] < w["evaluation_start"] for w in windows)


def test_insufficient_data_is_reported_instead_of_forced_into_training():
    pairs = prepare_exact_series(source(20), "Nadia APMC", "Nasik", 1)
    assert evaluate_series(pairs, 1, model_factory=MeanModel)["status"] == "insufficient_data"
