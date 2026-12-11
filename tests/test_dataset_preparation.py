"""Tests for exact-date target preparation."""

import hashlib

import pandas as pd
import pytest

from ml_engine.dataset_preparation.prepare_training_data import (
    REQUIRED_COLUMNS,
    build_training_dataset,
    prepare_crop,
)


def row(date, price, market="Market A", variety="Jyoti", commodity="Potato"):
    return {
        "Arrival_Date": date, "Commodity": commodity, "Market": market,
        "Variety": variety, "Min_Price": price - 2, "Modal_Price": price,
        "Max_Price": price + 2, "Source_Record_Count": 1,
        "year": int(date[:4]), "month": int(date[5:7]), "day": int(date[8:10]),
        "previous_observation_price": None,
    }


def sample(rows):
    return pd.DataFrame(rows)


def test_exact_one_day_target_alignment():
    data, missing = build_training_dataset(sample([
        row("2025-01-01", 10), row("2025-01-02", 20), row("2025-01-04", 40),
    ]), 1)
    assert missing == 2
    assert len(data) == 1
    assert data.iloc[0].Arrival_Date == pd.Timestamp("2025-01-01")
    assert data.iloc[0].target_price_1_day == 20


def test_exact_seven_day_target_alignment():
    data, missing = build_training_dataset(sample([
        row("2025-01-01", 10), row("2025-01-07", 70), row("2025-01-08", 80),
    ]), 7)
    assert missing == 2
    assert len(data) == 1
    assert data.iloc[0].target_price_7_days == 80


def test_targets_do_not_cross_market_or_variety_boundaries():
    data, missing = build_training_dataset(sample([
        row("2025-01-01", 10, market="A", variety="V1"),
        row("2025-01-02", 11, market="B", variety="V1"),
        row("2025-01-02", 12, market="A", variety="V2"),
        row("2025-01-02", 13, market="A", variety="V1"),
    ]), 1)
    assert missing == 3
    assert len(data) == 1
    assert data.iloc[0].target_price_1_day == 13


def test_missing_future_dates_are_excluded_without_zero_fill():
    data, missing = build_training_dataset(sample([
        row("2025-01-01", 10), row("2025-01-03", 30),
    ]), 1)
    assert data.empty
    assert missing == 2


def test_target_is_separate_and_not_added_as_an_input_feature():
    source = sample([row("2025-01-01", 10), row("2025-01-02", 20)])
    data, _ = build_training_dataset(source, 1)
    target_column = "target_price_1_day"
    input_columns = [column for column in data.columns if not column.startswith("target_price_")]
    assert target_column not in input_columns
    assert set(REQUIRED_COLUMNS).issubset(input_columns)
    assert data.iloc[0][target_column] == 20


def test_feature_input_file_is_unchanged(tmp_path):
    features_dir = tmp_path / "features"
    output_dir = tmp_path / "training"
    features_dir.mkdir()
    input_path = features_dir / "mandi_prices_potato_features.csv"
    pd.DataFrame([
        row("2025-01-01", 10), row("2025-01-02", 20), row("2025-01-08", 80),
    ]).to_csv(input_path, index=False)
    before = hashlib.sha256(input_path.read_bytes()).hexdigest()
    results = prepare_crop("potato", features_dir, output_dir)
    after = hashlib.sha256(input_path.read_bytes()).hexdigest()
    assert len(results) == 2
    assert before == after
    assert {result.output_path.name for result in results} == {
        "potato_1_day_training.csv", "potato_7_day_training.csv",
    }


def test_invalid_horizon_is_rejected():
    with pytest.raises(ValueError, match="horizon_days"):
        build_training_dataset(sample([row("2025-01-01", 10)]), 3)
