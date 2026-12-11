"""Tests for training experiment split, feature selection, and evaluation."""

import json

import numpy as np
import pandas as pd

from ml_engine.dataset_preparation.prepare_training_data import build_training_dataset
from ml_engine.features.engineer_features import engineer_features
from ml_engine.models.train_models import (
    _encode_splits,
    calculate_metrics,
    prepare_experiment_data,
    select_input_features,
    train_experiment,
)


def make_training_frame(horizon=1, include_apmc=False):
    dates = pd.date_range("2024-01-01", periods=180)
    rows = []
    market_series = [("Main Market", "Jyoti", 0), ("Main Market", "Other", 100)]
    if include_apmc:
        market_series.append(("Main Market APMC", "Jyoti", 200))
    for market, variety, offset in market_series:
        for day, date in enumerate(dates):
            price = 100 + offset + day
            rows.append({
                "Arrival_Date": date, "Commodity": "Potato", "Market": market,
                "Variety": variety, "Min_Price": price - 5, "Modal_Price": price,
                "Max_Price": price + 5, "Source_Record_Count": 1,
            })
    features = engineer_features(pd.DataFrame(rows))
    prepared, _ = build_training_dataset(features, horizon)
    return prepared


def test_feature_selection_excludes_raw_date_target_and_future_columns():
    frame = make_training_frame(1)
    frame["target_price_7_days"] = 777
    frame["future_price_hint"] = 999
    selected = select_input_features(frame, "target_price_1_day")
    assert "Arrival_Date" not in selected
    assert "target_price_1_day" not in selected
    assert "target_price_7_days" not in selected
    assert "future_price_hint" not in selected
    assert {"Market", "Variety", "previous_observation_price"}.issubset(selected)


def test_main_market_filter_excludes_apmc_without_merging_and_reuses_chronological_split():
    frame = make_training_frame(7, include_apmc=True)
    experiment = prepare_experiment_data(frame, 7)
    assert all("APMC" not in market for market, _ in experiment.eligible_combinations)
    assert set(experiment.frame.Market) == {"Main Market"}
    assert any("APMC-labelled" in item["reason"] for item in experiment.excluded_combinations)
    assert experiment.split_dates["purged_train"] > 0
    assert experiment.split_dates["purged_validation"] > 0
    assert experiment.split_dates["train"]["end"] < experiment.split_dates["validation"]["start"]
    assert experiment.split_dates["validation"]["end"] < experiment.split_dates["test"]["start"]


def test_metric_calculations():
    metrics = calculate_metrics([100, 200, 300], [110, 180, 330])
    assert metrics["MAE"] == 20
    assert np.isclose(metrics["RMSE"], np.sqrt(1400 / 3))
    assert np.isclose(metrics["MAPE_percent"], 10)
    assert np.isclose(metrics["R2"], 0.93)


def test_categorical_features_are_one_hot_encoded_from_training_categories():
    train = pd.DataFrame({"Market": ["Main Market"], "Variety": ["Jyoti"], "Modal_Price": [10]})
    validation = pd.DataFrame({"Market": ["APMC"], "Variety": ["Other"], "Modal_Price": [20]})
    test = pd.DataFrame({"Market": ["Main Market"], "Variety": ["Jyoti"], "Modal_Price": [30]})
    train_x, validation_x, test_x = _encode_splits(
        train, validation, test, ["Modal_Price", "Market", "Variety"]
    )
    assert list(train_x.columns) == list(validation_x.columns) == list(test_x.columns)
    assert "Market_Main Market" in train_x.columns
    assert validation_x.filter(like="Market_").sum(axis=1).iloc[0] == 0


class FakeXGBRegressor:
    def __init__(self, **params):
        self.params = params

    def fit(self, features, target, verbose=False):
        self.mean = float(np.mean(target))
        self.feature_columns = list(features.columns)
        return self

    def predict(self, features):
        return np.repeat(self.mean, len(features))

    def save_model(self, path):
        with open(path, "w", encoding="utf-8") as output:
            json.dump({"params": self.params, "mean": self.mean}, output)


def test_training_uses_same_test_rows_saves_model_and_report(tmp_path):
    training_dir = tmp_path / "training"
    model_dir = tmp_path / "models"
    report_dir = tmp_path / "reports"
    training_dir.mkdir()
    make_training_frame(1, include_apmc=True).to_csv(
        training_dir / "potato_1_day_training.csv", index=False
    )
    result = train_experiment(
        "potato", 1, training_dir, model_dir, report_dir,
        candidates=({"n_estimators": 2, "max_depth": 2, "learning_rate": 0.1},),
        model_factory=FakeXGBRegressor,
    )
    assert result["status"] == "trained"
    assert result["same_test_observation_count"] == result["split_dates"]["test"]["row_count"]
    assert "target_price_1_day" not in result["input_features"]
    assert "Arrival_Date" not in result["input_features"]
    assert all("APMC" not in combo["Market"] for combo in result["eligible_market_variety_combinations"])
    assert result["test_metrics_same_rows"]["baseline"]
    assert result["test_metrics_same_rows"]["xgboost"]
    assert (model_dir / "potato_1_day_xgboost.json").is_file()
    assert (model_dir / "potato_1_day_baseline.json").is_file()
    manifest = json.loads((report_dir / "potato_1_day_report.json").read_text())
    assert manifest["split_dates"]["train"]["dates"]
    assert manifest["validation_candidates"]


def test_insufficient_data_is_reported_as_skipped(tmp_path):
    training_dir = tmp_path / "training"
    training_dir.mkdir()
    make_training_frame(7).head(10).to_csv(training_dir / "potato_7_day_training.csv", index=False)
    result = train_experiment(
        "potato", 7, training_dir, tmp_path / "models", tmp_path / "reports",
        model_factory=FakeXGBRegressor,
    )
    assert result["status"] == "skipped"
    assert "Insufficient" in result["reason"] or "No non-APMC" in result["reason"]
