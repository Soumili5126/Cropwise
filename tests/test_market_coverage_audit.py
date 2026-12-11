import json
from datetime import date, timedelta

import pandas as pd
import pytest

from ml_engine.evaluation.market_coverage_audit import (
    CoverageAuditError,
    build_coverage_audit,
    run_audit,
)


def _write_fixture(processed, training, registry, as_of):
    processed.mkdir(parents=True, exist_ok=True)
    training.mkdir(parents=True, exist_ok=True)
    rows = []
    for market, ages, base_price in (
        ("Bara Bazar (Posta Bazar)", [0, 29, 30, 90, 180, 365], 1200),
        ("Bara Bazar (Posta Bazar) APMC", [45], 1400),
    ):
        for index, age in enumerate(ages):
            rows.append({
                "Commodity": "Potato", "Market": market, "Variety": "Jyoti",
                "Arrival_Date": (as_of - timedelta(days=age)).isoformat(),
                "Modal_Price": base_price + index,
            })
    clean_path = processed / "mandi_prices_potato_cleaned.csv"
    pd.DataFrame(rows).to_csv(clean_path, index=False)

    training_rows = []
    for market in ("Bara Bazar (Posta Bazar)", "Bara Bazar (Posta Bazar) APMC"):
        for offset in range(60):
            training_rows.append({
                "Commodity": "Potato", "Market": market, "Variety": "Jyoti",
                "Arrival_Date": (as_of - timedelta(days=100 + offset)).isoformat(),
            })
    pd.DataFrame(training_rows).to_csv(training / "potato_1_day_training.csv", index=False)
    pd.DataFrame(training_rows).to_csv(training / "potato_7_day_training.csv", index=False)
    registry.write_text(json.dumps({"models": [
        {
            "crop": "potato", "forecast_horizon_days": 1,
            "selected_algorithm": "persistence", "model_version": "test-v1",
            "model_artifact_path": None,
            "eligible_market_variety_combinations": [
                {"Market": "Bara Bazar (Posta Bazar)", "Variety": "Jyoti"},
            ],
        },
        {
            "crop": "potato", "forecast_horizon_days": 7,
            "selected_algorithm": "xgboost", "model_version": "test-v2",
            "model_artifact_path": "missing-model.json",
            "eligible_market_variety_combinations": [
                {"Market": "Bara Bazar (Posta Bazar)", "Variety": "Jyoti"},
            ],
        },
    ]}), encoding="utf-8")
    return clean_path


def test_coverage_windows_freshness_and_latest_price_are_exact(tmp_path):
    as_of = date(2026, 11, 26)
    processed, training = tmp_path / "processed", tmp_path / "training"
    registry = tmp_path / "registry.json"
    _write_fixture(processed, training, registry, as_of)

    report, summary = build_coverage_audit(
        as_of_date=as_of, processed_dir=processed, training_dir=training,
        registry_path=registry, crops=("potato",),
    )
    regular = report.loc[
        report["Market"].eq("Bara Bazar (Posta Bazar)") & report["Forecast_Horizon_Days"].eq(1)
    ].iloc[0]
    apmc = report.loc[
        report["Market"].eq("Bara Bazar (Posta Bazar) APMC") & report["Forecast_Horizon_Days"].eq(1)
    ].iloc[0]

    assert regular["Total_Observations"] == 6
    assert regular["First_Observation_Date"] == (as_of - timedelta(days=365)).isoformat()
    assert regular["Latest_Observation_Date"] == as_of.isoformat()
    assert regular["Days_Since_Latest"] == 0
    assert regular["Latest_Modal_Price"] == 1200
    assert regular["Observations_Last_30_Days"] == 3
    assert regular["Observations_Last_90_Days"] == 4
    assert regular["Observations_Last_180_Days"] == 5
    assert regular["Observations_Last_365_Days"] == 6
    assert regular["Freshness_Status"] == "fresh"
    assert apmc["Freshness_Status"] == "stale"
    assert apmc["Days_Since_Latest"] == 45
    assert summary["crops"]["potato"]["series_combinations"] == 2


def test_registry_matching_and_training_sufficiency_keep_market_labels_separate(tmp_path):
    as_of = date(2026, 11, 26)
    processed, training = tmp_path / "processed", tmp_path / "training"
    registry = tmp_path / "registry.json"
    _write_fixture(processed, training, registry, as_of)

    report, _ = build_coverage_audit(
        as_of_date=as_of, processed_dir=processed, training_dir=training,
        registry_path=registry, crops=("potato",),
    )
    regular = report.loc[report["Market"].eq("Bara Bazar (Posta Bazar)")]
    apmc = report.loc[report["Market"].eq("Bara Bazar (Posta Bazar) APMC")]
    assert regular["Registered_Model"].all()
    assert not regular["Sufficient_Historical_Observations"].any()
    assert regular["Sufficient_Chronological_Training_Observations"].all()
    assert set(regular["Supervised_Training_Rows"]) == {35, 41}
    assert not apmc["Registered_Model"].any()
    assert not apmc["Sufficient_Historical_Observations"].any()
    assert apmc["Sufficient_Chronological_Training_Observations"].all()
    assert set(report["Market"].unique()) == {
        "Bara Bazar (Posta Bazar)", "Bara Bazar (Posta Bazar) APMC",
    }
    xgboost = regular.loc[regular["Forecast_Horizon_Days"].eq(7)].iloc[0]
    assert xgboost["Registered_Algorithm"] == "xgboost"
    assert xgboost["Model_Artifact_Status"] == "missing"


def test_audit_writes_readable_reports_without_modifying_cleaned_data(tmp_path):
    as_of = date(2026, 11, 26)
    processed, training = tmp_path / "processed", tmp_path / "training"
    registry = tmp_path / "registry.json"
    clean_path = _write_fixture(processed, training, registry, as_of)
    source_bytes = clean_path.read_bytes()
    csv_path, text_path = tmp_path / "reports/coverage.csv", tmp_path / "reports/coverage.txt"

    frame, _ = run_audit(
        as_of_date=as_of, processed_dir=processed, training_dir=training,
        registry_path=registry, csv_path=csv_path, text_path=text_path,
        crops=("potato",),
    )

    assert len(frame) == 4
    assert csv_path.is_file() and text_path.is_file()
    content = text_path.read_text(encoding="utf-8")
    assert "OVERALL DATASET SUMMARY" in content
    assert "MARKET-WISE COVERAGE" in content
    assert "Bara Bazar (Posta Bazar) APMC" in content
    assert "COMBINATIONS WITH INSUFFICIENT MODEL TRAINING DATA" in content
    assert clean_path.read_bytes() == source_bytes


def test_missing_or_duplicate_cleaned_inputs_fail_with_clear_errors(tmp_path):
    processed, training = tmp_path / "processed", tmp_path / "training"
    registry = tmp_path / "registry.json"
    registry.write_text('{"models": []}', encoding="utf-8")
    with pytest.raises(CoverageAuditError, match="Missing cleaned dataset"):
        build_coverage_audit(
            as_of_date=date(2026, 11, 26), processed_dir=processed,
            training_dir=training, registry_path=registry, crops=("potato",),
        )

    processed.mkdir()
    duplicate = pd.DataFrame([
        {"Commodity": "Potato", "Market": "Market", "Variety": "Jyoti",
         "Arrival_Date": "2026-11-25", "Modal_Price": 100},
        {"Commodity": "Potato", "Market": "Market", "Variety": "Jyoti",
         "Arrival_Date": "2026-11-25", "Modal_Price": 110},
    ])
    duplicate.to_csv(processed / "mandi_prices_potato_cleaned.csv", index=False)
    with pytest.raises(CoverageAuditError, match="duplicate observation keys"):
        build_coverage_audit(
            as_of_date=date(2026, 11, 26), processed_dir=processed,
            training_dir=training, registry_path=registry, crops=("potato",),
        )
