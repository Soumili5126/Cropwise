"""Tests for the registry-driven prediction engine using temporary local data."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_engine.models.build_model_registry import REGISTRY_PATH
from ml_engine.prediction.exceptions import (
    InsufficientHistoryError,
    InvalidPriceError,
    MissingFeaturesError,
    MissingModelArtifactError,
    NoHistoricalObservationsError,
    UnknownMarketError,
    UnknownVarietyError,
    UnsupportedCommodityError,
    UnsupportedHorizonError,
)
from ml_engine.prediction.prediction_service import PredictionService


EXPECTED_SELECTIONS = {
    ("potato", 1): "persistence",
    ("potato", 7): "persistence",
    ("tomato", 1): "persistence",
    ("tomato", 7): "persistence",
    ("onion", 1): "xgboost",
    ("onion", 7): "persistence",
}


class FakeModel:
    def __init__(self, prediction=777.25):
        self.prediction = prediction
        self.features = None

    def predict(self, features):
        self.features = features.copy()
        return np.asarray([self.prediction])


class FakeModelLoader:
    def __init__(self, model=None):
        self.model = model or FakeModel()

    def load(self, registry_entry):
        return self.model


def _write_registry(tmp_path: Path, *, algorithm_override=None, missing_feature=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    for entry in registry["models"]:
        if algorithm_override and (entry["crop"], entry["forecast_horizon_days"]) == algorithm_override[:2]:
            entry["selected_algorithm"] = algorithm_override[2]
        if missing_feature and entry["crop"] == "onion" and entry["forecast_horizon_days"] == 1:
            entry["feature_columns"].append("not_a_real_feature")
    path = tmp_path / "model_registry.json"
    path.write_text(json.dumps(registry), encoding="utf-8")
    return registry, path


def _raw_row(commodity, market, variety, date, price):
    return {
        "Arrival_Date": date,
        "Commodity": commodity.title(),
        "Market": market,
        "Variety": variety,
        "Min_Price": price - 5,
        "Modal_Price": price,
        "Max_Price": price + 5,
        "Source_Record_Count": 1,
    }


def _write_processed_data(tmp_path, registry, *, dates=("2025-01-01", "2025-01-02"), prices=(100.0, 115.0)):
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(exist_ok=True)
    for crop in {entry["crop"] for entry in registry["models"]}:
        first_horizon = next(entry for entry in registry["models"] if entry["crop"] == crop)
        rows = []
        for combination in first_horizon["eligible_market_variety_combinations"]:
            for date, price in zip(dates, prices):
                rows.append(_raw_row(
                    crop, combination["Market"], combination["Variety"], date, price,
                ))
        pd.DataFrame(rows).to_csv(processed_dir / f"mandi_prices_{crop}_cleaned.csv", index=False)
    return processed_dir


@pytest.fixture
def setup_prediction(tmp_path):
    registry, registry_path = _write_registry(tmp_path)
    processed_dir = _write_processed_data(tmp_path, registry)
    model = FakeModel()
    service = PredictionService(
        registry_path=registry_path,
        processed_dir=processed_dir,
        project_root=tmp_path,
        model_loader=FakeModelLoader(model),
        max_staleness_days=30,
        as_of_date=date(2025, 1, 3),
    )
    return registry, processed_dir, service, model


@pytest.mark.parametrize(
    ("crop", "horizon", "algorithm"),
    [(crop, horizon, algorithm) for (crop, horizon), algorithm in EXPECTED_SELECTIONS.items()],
)
def test_all_six_registry_strategies_return_valid_predictions(setup_prediction, crop, horizon, algorithm):
    registry, _, service, model = setup_prediction
    entry = next(row for row in registry["models"]
                 if row["crop"] == crop and row["forecast_horizon_days"] == horizon)
    combination = entry["eligible_market_variety_combinations"][0]

    result = service.predict(crop, combination["Market"], combination["Variety"], horizon)

    assert result == {
        "commodity": crop,
        "market": combination["Market"],
        "variety": combination["Variety"],
        "horizon_days": horizon,
        "last_observed_date": "2025-01-02",
        "last_observed_price": 115.0,
        "predicted_price": 777.25 if algorithm == "xgboost" else 115.0,
        "forecast_change_percent": pytest.approx(((777.25 if algorithm == "xgboost" else 115.0) / 115.0 - 1) * 100),
        "historical_trend_percent": pytest.approx(15.0),
        "explanation": (
            f"The {horizon}-day estimate is "
            f"{abs(((777.25 if algorithm == 'xgboost' else 115.0) / 115.0 - 1) * 100):.1f}% "
            f"{'above' if algorithm == 'xgboost' else 'equal to'} the last observed modal price. "
            "The last observed price was up 15.0% from the prior observation."
        ),
        "price_unit": "INR/quintal",
        "model_type": algorithm,
        "model_version": "provisional-v1.0.0",
        "status": "success",
        "data_freshness_status": "fresh",
        "days_since_last_observation": 1,
        "stale_data_warning": None,
    }
    if algorithm == "xgboost":
        assert model.features.columns.tolist() == entry["encoded_model_input_columns"]


def test_xgboost_uses_training_feature_order_and_past_only_historical_features(setup_prediction):
    registry, processed_dir, service, model = setup_prediction
    entry = next(row for row in registry["models"]
                 if row["crop"] == "onion" and row["forecast_horizon_days"] == 1)
    combination = entry["eligible_market_variety_combinations"][0]
    source_path = processed_dir / "mandi_prices_onion_cleaned.csv"
    source = pd.read_csv(source_path)
    source["target_price_1_day"] = 999999.0
    source["future_price_hint"] = 888888.0
    source.to_csv(source_path, index=False)

    service.predict("onion", combination["Market"], combination["Variety"], 1)

    features = model.features.iloc[0]
    assert model.features.columns.tolist() == entry["encoded_model_input_columns"]
    assert "Arrival_Date" not in model.features.columns
    assert not any("target_price" in column or "future" in column for column in model.features.columns)
    assert features["previous_observation_price"] == 100.0
    assert features["rolling_mean_previous_7_days"] == 100.0
    assert features["rolling_mean_previous_30_days"] == 100.0
    assert pd.isna(features["price_7_days_earlier"])
    # Current price is available when the forecast is requested; no later row is used.
    assert features["Modal_Price"] == 115.0


def test_uncovered_one_day_series_uses_its_own_latest_price_as_baseline(setup_prediction):
    _, processed_dir, service, model = setup_prediction
    path = processed_dir / "mandi_prices_onion_cleaned.csv"
    rows = pd.read_csv(path)
    rows = pd.concat([rows, pd.DataFrame([
        _raw_row("onion", "Uncovered market", "Nasik", "2025-01-02", 230.0),
    ])], ignore_index=True)
    rows.to_csv(path, index=False)

    result = service.predict("onion", "Uncovered market", "Nasik", 1)

    assert result["predicted_price"] == 230.0
    assert result["model_type"] == "persistence"
    assert result["model_version"] == "persistence-fallback-v1"
    assert "does not cover" in result["explanation"]
    assert model.features is None


def test_market_and_variety_are_filtered_exactly_without_cross_series_price_borrowing(setup_prediction):
    registry, processed_dir, service, _ = setup_prediction
    path = processed_dir / "mandi_prices_potato_cleaned.csv"
    extra = pd.DataFrame([
        _raw_row("potato", "Bara Bazar (Posta Bazar)", "Jyoti", "2025-01-03", 999.0),
    ])
    pd.concat([pd.read_csv(path), extra], ignore_index=True).to_csv(path, index=False)
    entry = next(row for row in registry["models"]
                 if row["crop"] == "potato" and row["forecast_horizon_days"] == 1)
    other_combo = entry["eligible_market_variety_combinations"][1]

    result = service.predict("potato", other_combo["Market"], other_combo["Variety"], 1)

    assert result["variety"] == other_combo["Variety"]
    assert result["last_observed_date"] == "2025-01-02"
    assert result["last_observed_price"] == 115.0


def test_latest_observation_is_selected_and_apmc_label_stays_separate(setup_prediction):
    registry, processed_dir, service, _ = setup_prediction
    path = processed_dir / "mandi_prices_potato_cleaned.csv"
    rows = pd.read_csv(path)
    rows = pd.concat([rows, pd.DataFrame([
        _raw_row("potato", "Bara Bazar (Posta Bazar)", "Jyoti", "2025-01-03", 130.0),
        _raw_row("potato", "Bara Bazar (Posta Bazar) APMC", "Jyoti", "2025-01-03", 999.0),
    ])], ignore_index=True)
    rows.to_csv(path, index=False)
    result = service.predict("potato", "Bara Bazar (Posta Bazar)", "Jyoti", 1)
    assert result["last_observed_date"] == "2025-01-03"
    assert result["last_observed_price"] == 130.0
    assert result["predicted_price"] == 130.0


def test_stale_observation_is_explicit_and_reports_age(setup_prediction):
    _, processed_dir, _, _ = setup_prediction
    project_root = processed_dir.parent
    service = PredictionService(
        project_root / "model_registry.json",
        processed_dir,
        project_root,
        FakeModelLoader(),
        max_staleness_days=30,
        as_of_date=date(2025, 3, 15),
    )
    result = service.predict("potato", "Bara Bazar (Posta Bazar)", "Jyoti", 1)
    assert result["status"] == "stale_data"
    assert result["data_freshness_status"] == "stale"
    assert result["days_since_last_observation"] == 72
    assert "72 days old" in result["stale_data_warning"]


def test_explanation_reports_unavailable_trend_for_single_observation(setup_prediction):
    _, processed_dir, service, _ = setup_prediction
    path = processed_dir / "mandi_prices_potato_cleaned.csv"
    pd.DataFrame([_raw_row("potato", "Bara Bazar (Posta Bazar)", "Jyoti", "2025-01-02", 115.0)]).to_csv(
        path, index=False,
    )

    result = service.predict("potato", "Bara Bazar (Posta Bazar)", "Jyoti", 1)

    assert result["forecast_change_percent"] == 0
    assert result["historical_trend_percent"] is None
    assert "previous valid observation is unavailable" in result["explanation"]


def test_unknown_market_and_unknown_variety_raise_distinct_errors(setup_prediction):
    _, _, service, _ = setup_prediction
    with pytest.raises(UnknownMarketError):
        service.predict("potato", "Unknown Market", "Jyoti", 1)
    with pytest.raises(UnknownVarietyError):
        service.predict("potato", "Bara Bazar (Posta Bazar)", "Unknown Variety", 1)


def test_missing_history_and_registry_requests_raise_meaningful_errors(tmp_path):
    registry, registry_path = _write_registry(tmp_path)
    empty_processed = tmp_path / "empty_processed"
    empty_processed.mkdir()
    service = PredictionService(registry_path, empty_processed, tmp_path, FakeModelLoader())
    with pytest.raises(NoHistoricalObservationsError):
        service.predict("potato", "Bara Bazar (Posta Bazar)", "Jyoti", 1)
    with pytest.raises(UnsupportedCommodityError):
        service.predict("carrot", "Market", "Variety", 1)
    with pytest.raises(UnsupportedHorizonError):
        service.predict("potato", "Market", "Variety", 3)
    assert len(registry["models"]) == 6


def test_missing_model_artifact_and_missing_feature_columns_are_reported(setup_prediction, tmp_path):
    registry, processed_dir, _, _ = setup_prediction
    onion = next(row for row in registry["models"]
                 if row["crop"] == "onion" and row["forecast_horizon_days"] == 1)
    combination = onion["eligible_market_variety_combinations"][0]

    no_artifact_service = PredictionService(
        tmp_path / "model_registry.json", processed_dir, tmp_path,
    )
    with pytest.raises(MissingModelArtifactError):
        no_artifact_service.predict("onion", combination["Market"], combination["Variety"], 1)

    bad_registry, bad_registry_path = _write_registry(tmp_path / "bad_schema", missing_feature=True)
    bad_service = PredictionService(
        bad_registry_path, processed_dir, tmp_path, FakeModelLoader(),
    )
    with pytest.raises(MissingFeaturesError):
        bad_service.predict("onion", combination["Market"], combination["Variety"], 1)


def test_insufficient_history_invalid_prices_and_invalid_model_output(setup_prediction, tmp_path):
    registry, processed_dir, _, _ = setup_prediction
    onion = next(row for row in registry["models"]
                 if row["crop"] == "onion" and row["forecast_horizon_days"] == 1)
    combination = onion["eligible_market_variety_combinations"][0]
    source = processed_dir / "mandi_prices_onion_cleaned.csv"
    rows = pd.read_csv(source)
    rows = rows.loc[rows.Arrival_Date.eq("2025-01-02")]
    rows.to_csv(source, index=False)
    service = PredictionService(
        tmp_path / "model_registry.json", processed_dir, tmp_path, FakeModelLoader(),
    )
    with pytest.raises(InsufficientHistoryError):
        service.predict("onion", combination["Market"], combination["Variety"], 1)

    rows["Modal_Price"] = 0
    rows.to_csv(source, index=False)
    with pytest.raises(InvalidPriceError):
        service.predict("onion", combination["Market"], combination["Variety"], 1)

    rows["Modal_Price"] = 115
    rows["Min_Price"] = 110
    rows["Max_Price"] = 120
    prior = pd.DataFrame([_raw_row(
        "onion", combination["Market"], combination["Variety"], "2025-01-01", 100.0,
    )])
    pd.concat([rows, prior], ignore_index=True).to_csv(source, index=False)
    invalid_model = PredictionService(
        tmp_path / "model_registry.json", processed_dir, tmp_path,
        FakeModelLoader(FakeModel(float("nan"))),
    )
    with pytest.raises(InvalidPriceError):
        invalid_model.predict("onion", combination["Market"], combination["Variety"], 1)


def test_registry_is_strategy_source_of_truth_and_provisional():
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    assert registry["registry_status"].startswith("provisional")
    assert registry["final_test_used_for_model_selection"] is False
    assert {
        (entry["crop"], entry["forecast_horizon_days"]): entry["selected_algorithm"]
        for entry in registry["models"]
    } == EXPECTED_SELECTIONS
