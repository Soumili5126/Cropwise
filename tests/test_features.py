"""Tests for leakage-safe mandi time-series features."""

import pandas as pd
import pytest

from ml_engine.features.engineer_features import (
    BASE_COLUMNS,
    FEATURE_COLUMNS,
    FeatureEngineeringError,
    engineer_features,
    run_pipeline,
)


def record(date, price, market="Market A", variety="Jyoti", commodity="Potato"):
    return {
        "Arrival_Date": date, "Commodity": commodity, "Market": market,
        "Variety": variety, "Min_Price": price - 2, "Modal_Price": price,
        "Max_Price": price + 2, "Source_Record_Count": 1,
    }


def features(rows):
    return engineer_features(pd.DataFrame(rows)[BASE_COLUMNS])


def test_output_is_chronological_and_preserves_source_columns():
    data = features([record("2025-01-03", 30), record("2025-01-01", 10), record("2025-01-02", 20)])
    assert data.Arrival_Date.is_monotonic_increasing
    assert all(column in data.columns for column in BASE_COLUMNS)
    assert all(column in data.columns for column in FEATURE_COLUMNS)
    assert data.Commodity.tolist() == ["Potato", "Potato", "Potato"]


def test_commodity_is_preserved_through_grouped_feature_generation():
    source = pd.DataFrame([
        record("2025-01-01", 10, commodity="Potato"),
        record("2025-01-02", 20, commodity="Potato"),
        record("2025-01-02", 200, commodity="Tomato"),
    ])[BASE_COLUMNS]
    data = engineer_features(source)
    assert set(data.Commodity) == {"Potato", "Tomato"}
    potato_next = data.loc[(data.Commodity == "Potato") & (data.Arrival_Date == "2025-01-02")].iloc[0]
    tomato = data.loc[data.Commodity == "Tomato"].iloc[0]
    assert potato_next.previous_observation_price == 10
    assert pd.isna(tomato.previous_observation_price)


def test_markets_and_varieties_have_separate_histories():
    data = features([
        record("2025-01-01", 10, market="A", variety="V1"),
        record("2025-01-02", 20, market="A", variety="V1"),
        record("2025-01-02", 200, market="B", variety="V1"),
        record("2025-01-02", 500, market="A", variety="V2"),
    ])
    row = data.loc[(data.Market == "A") & (data.Variety == "V1") & (data.Arrival_Date == "2025-01-02")].iloc[0]
    assert row.previous_observation_price == 10
    others = data.loc[(data.Arrival_Date == "2025-01-02") & ~((data.Market == "A") & (data.Variety == "V1"))]
    assert others.previous_observation_price.isna().all()


def test_previous_available_and_exact_calendar_day_lags():
    data = features([
        record("2025-01-01", 10), record("2025-01-03", 30),
        record("2025-01-08", 80), record("2025-01-31", 310),
    ])
    jan3 = data.loc[data.Arrival_Date == "2025-01-03"].iloc[0]
    assert jan3.previous_observation_price == 10
    assert pd.isna(jan3.price_7_days_earlier)  # Jan 1 is not exactly seven days earlier.
    jan8 = data.loc[data.Arrival_Date == "2025-01-08"].iloc[0]
    assert jan8.price_7_days_earlier == 10
    jan31 = data.loc[data.Arrival_Date == "2025-01-31"].iloc[0]
    assert jan31.price_30_days_earlier == 10


def test_rolling_means_use_only_strictly_prior_calendar_days():
    data = features([
        record("2025-01-01", 10), record("2025-01-03", 30),
        record("2025-01-09", 80),
    ])
    jan3 = data.loc[data.Arrival_Date == "2025-01-03"].iloc[0]
    assert jan3.rolling_mean_previous_7_days == 10
    jan9 = data.loc[data.Arrival_Date == "2025-01-09"].iloc[0]
    # Jan 1 falls outside the preceding seven calendar days; Jan 3 is included.
    assert jan9.rolling_mean_previous_7_days == 30


def test_missing_history_stays_missing_and_no_future_data_leaks():
    data = features([record("2025-01-02", 20), record("2025-01-04", 40)])
    first, second = data.iloc[0], data.iloc[1]
    assert pd.isna(first.previous_observation_price)
    assert pd.isna(first.price_7_days_earlier)
    assert pd.isna(first.rolling_mean_previous_7_days)
    assert second.previous_observation_price == 20
    assert second.rolling_mean_previous_7_days == 20


def test_future_change_does_not_change_prior_features():
    earlier = [record("2025-01-01", 10), record("2025-01-02", 20)]
    baseline = features(earlier)
    changed = features([*earlier, record("2025-01-03", 999)])
    cols = FEATURE_COLUMNS
    pd.testing.assert_frame_equal(baseline[cols], changed.iloc[:2][cols])


def test_missing_cleaned_files_are_skipped(tmp_path):
    with pytest.warns(RuntimeWarning, match="Missing cleaned dataset"):
        assert run_pipeline(tmp_path, tmp_path / "features") == []


def test_failed_feature_publication_preserves_previous_output(tmp_path, monkeypatch):
    from pathlib import Path
    import ml_engine.data_collection.atomic_publish as atomic_publish

    processed = tmp_path / "processed"
    output = processed / "features"
    processed.mkdir()
    output.mkdir(parents=True)
    pd.DataFrame([record("2025-01-01", 100)]).to_csv(
        processed / "mandi_prices_potato_cleaned.csv", index=False,
    )
    destination = output / "mandi_prices_potato_features.csv"
    destination.write_text("previous-features", encoding="utf-8")
    original_replace = atomic_publish.os.replace
    failed = False

    def fail_once(source, target):
        nonlocal failed
        if Path(target) == destination and not failed:
            failed = True
            raise OSError("simulated interrupted write")
        return original_replace(source, target)

    monkeypatch.setattr(atomic_publish.os, "replace", fail_once)
    with pytest.warns(RuntimeWarning, match="could not safely publish features"):
        assert run_pipeline(processed, output) == []
    assert destination.read_text(encoding="utf-8") == "previous-features"
    assert not list(output.glob("*.tmp"))


def test_missing_required_columns_fail_clearly():
    with pytest.raises(FeatureEngineeringError, match="Missing required columns"):
        engineer_features(pd.DataFrame({"Arrival_Date": []}))
