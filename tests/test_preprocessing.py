"""Offline unit tests for mandi price preprocessing."""

import pandas as pd
import pytest
from pathlib import Path

from ml_engine.preprocessing.preprocess_mandi_data import (
    PreprocessingError,
    latest_csv,
    preprocess_crop,
    preprocess_file,
    preprocess_frame,
    run_pipeline,
)
from ml_engine.evaluation.data_quality import build_crop_quality_report


def row(**updates):
    values = {
        "Arrival_Date": "02/01/2025", "Market": "Market A", "Commodity": "Potato",
        "Variety": "Jyoti", "Grade": "FAQ", "Min_Price": "10",
        "Modal_Price": "15", "Max_Price": "20",
    }
    values.update(updates)
    return values


def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_preprocess_converts_types_filters_and_aggregates(tmp_path):
    source = write_csv(tmp_path / "input.csv", [
        row(Min_Price="10", Modal_Price="15", Max_Price="20"),
        row(Min_Price="20", Modal_Price="25", Max_Price="30"),
        row(Grade="A"),
        row(Commodity="Onion", Variety="Red"),
        row(Arrival_Date="bad"),
        row(Market="Market B"),
    ])
    data, before = preprocess_file(source)
    assert before == 6
    assert len(data) == 2
    market_a = data.loc[data.Market == "Market A"].iloc[0]
    assert market_a.Min_Price == 15 and market_a.Modal_Price == 20 and market_a.Max_Price == 25
    assert market_a.Source_Record_Count == 2
    assert set(data.Market) == {"Market A", "Market B"}
    assert pd.api.types.is_datetime64_any_dtype(data.Arrival_Date)


def test_invalid_price_ranges_are_excluded_and_valid_source_rows_remain():
    data, before = preprocess_frame(pd.DataFrame([
        row(), row(Min_Price="25", Modal_Price="20", Max_Price="30"),
        row(Min_Price="10", Modal_Price="35", Max_Price="30"),
        row(Min_Price="0", Modal_Price="15", Max_Price="20"),
        row(Min_Price="1", Modal_Price="inf", Max_Price="20"),
    ]))
    assert before == 5
    assert len(data) == 1
    assert data.iloc[0].Source_Record_Count == 1


def test_onion_red_is_excluded_case_insensitively(tmp_path):
    source = write_csv(tmp_path / "input.csv", [row(Commodity="Onion", Variety="rEd")])
    data, _ = preprocess_file(source)
    assert data.empty


def test_latest_file_uses_modification_time(tmp_path):
    first = write_csv(tmp_path / "mandi_prices_tomato_older.csv", [row()])
    second = write_csv(tmp_path / "mandi_prices_tomato_newer.csv", [row()])
    import os
    os.utime(first, (1, 1))
    os.utime(second, (2, 2))
    assert latest_csv("tomato", tmp_path) == second


def test_missing_file_skips_and_malformed_file_warns(tmp_path):
    with pytest.warns(RuntimeWarning, match="No raw CSV"):
        assert preprocess_crop("potato", tmp_path, tmp_path / "out") is None
    bad = tmp_path / "mandi_prices_potato_bad.csv"
    bad.write_text("unexpected\nvalue\n", encoding="utf-8")
    with pytest.warns(RuntimeWarning, match="missing required columns"):
        assert run_pipeline(tmp_path, tmp_path / "out") == []


def test_missing_required_columns_raise_directly(tmp_path):
    source = write_csv(tmp_path / "bad.csv", [{"Market": "A"}])
    with pytest.raises(PreprocessingError, match="missing required columns"):
        preprocess_file(source)


def test_preprocess_writes_output_and_summary(tmp_path, capsys):
    raw = tmp_path / "raw"
    output = tmp_path / "processed"
    raw.mkdir()
    write_csv(raw / "mandi_prices_potato_test.csv", [row()])
    result = preprocess_crop("potato", raw, output)
    assert result is not None and result.output_path.exists()
    saved = pd.read_csv(result.output_path)
    assert list(saved.columns)[-1] == "Source_Record_Count"
    summary = capsys.readouterr().out
    assert "Records before: 1; after: 1" in summary
    assert "Market counts" in summary and "Duplicate keys remaining: 0" in summary
    quality_path = output / "data_quality" / "potato_series_quality.csv"
    quality = pd.read_csv(quality_path)
    assert quality.loc[0, "valid_observations"] == 1
    assert quality.loc[0, "freshness_status"] == "stale"


def test_quality_report_counts_duplicates_conflicts_and_flags_anomalies():
    source = pd.DataFrame([
        row(Arrival_Date="01/01/2025", Min_Price=90, Modal_Price=100, Max_Price=110),
        row(Arrival_Date="02/01/2025", Min_Price=91, Modal_Price=101, Max_Price=111),
        row(Arrival_Date="02/01/2025", Min_Price=91, Modal_Price=101, Max_Price=111),
        row(Arrival_Date="02/01/2025", Min_Price=95, Modal_Price=105, Max_Price=115),
        row(Arrival_Date="03/01/2025", Min_Price=190, Modal_Price=200, Max_Price=210),
    ])
    cleaned, _ = preprocess_frame(source)
    report = build_crop_quality_report(source, cleaned, "potato", as_of_date=pd.Timestamp("2025-01-03").date())
    item = report.iloc[0]
    assert item.duplicate_observations == 2
    assert item.conflicting_observation_keys == 1
    assert item.valid_observations == 3
    assert item.anomaly_count >= 1
    assert "price_change_over_50_percent" in item.anomaly_flags


def test_failed_cleaning_preserves_previous_output(tmp_path):
    raw, output = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir(); output.mkdir()
    write_csv(raw / "mandi_prices_potato_bad.csv", [row(Min_Price="90", Modal_Price="10", Max_Price="5")])
    previous = output / "mandi_prices_potato_cleaned.csv"
    previous.write_text("previous-valid-output", encoding="utf-8")
    with pytest.warns(RuntimeWarning, match="No valid potato observations"):
        assert run_pipeline(raw, output) == []
    assert previous.read_text(encoding="utf-8") == "previous-valid-output"


def test_atomic_preprocessing_publication_rolls_back_related_outputs(tmp_path, monkeypatch):
    import ml_engine.data_collection.atomic_publish as atomic_publish

    raw, output = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir(); output.mkdir()
    write_csv(raw / "mandi_prices_potato_valid.csv", [row()])
    cleaned = output / "mandi_prices_potato_cleaned.csv"
    report = output / "data_quality" / "potato_series_quality.csv"
    cleaned.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True)
    cleaned.write_text("old-cleaned", encoding="utf-8")
    report.write_text("old-report", encoding="utf-8")
    original_replace = atomic_publish.os.replace
    failed = False

    def fail_report_once(source, destination):
        nonlocal failed
        if Path(destination) == report and not failed:
            failed = True
            raise OSError("simulated interruption")
        return original_replace(source, destination)

    monkeypatch.setattr(atomic_publish.os, "replace", fail_report_once)
    with pytest.warns(RuntimeWarning, match="safely publish"):
        assert run_pipeline(raw, output) == []
    assert cleaned.read_text(encoding="utf-8") == "old-cleaned"
    assert report.read_text(encoding="utf-8") == "old-report"
    assert not list(output.rglob("*.tmp"))
