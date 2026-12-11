import json
from datetime import date, timedelta

import pandas as pd

from ml_engine.dataset_preparation.prepare_training_data import build_training_dataset
from ml_engine.evaluation.apmc_training_eligibility_audit import (
    build_apmc_eligibility_audit,
    run_audit,
)


def _write_inputs(tmp_path):
    processed = tmp_path / "processed"
    features_dir = processed / "features"
    training_dir = processed / "training"
    features_dir.mkdir(parents=True)
    training_dir.mkdir(parents=True)

    rows = []
    # Long-standing non-APMC history establishes a training cutoff before 2025.
    for index in range(100):
        rows.append({
            "Arrival_Date": (date(2020, 1, 1) + timedelta(days=index)).isoformat(),
            "Commodity": "Potato", "Market": "Main Market", "Variety": "Jyoti",
            "Min_Price": 90, "Modal_Price": 100 + index, "Max_Price": 110,
            "Source_Record_Count": 1, "previous_observation_price": 99 + index,
        })
    # This recent APMC history has many valid labels but is entirely post-cutoff.
    for index in range(40):
        rows.append({
            "Arrival_Date": (date(2025, 1, 1) + timedelta(days=index)).isoformat(),
            "Commodity": "Potato", "Market": "Bara Bazar (Posta Bazar) APMC", "Variety": "Jyoti",
            "Min_Price": 190, "Modal_Price": 200 + index, "Max_Price": 210,
            "Source_Record_Count": 1, "previous_observation_price": 199 + index,
        })
    cleaned = pd.DataFrame(rows)
    cleaned_path = processed / "mandi_prices_potato_cleaned.csv"
    cleaned.to_csv(cleaned_path, index=False)
    feature_path = features_dir / "mandi_prices_potato_features.csv"
    cleaned.to_csv(feature_path, index=False)
    for horizon in (1, 7):
        training, _ = build_training_dataset(cleaned, horizon)
        training.to_csv(training_dir / f"potato_{horizon}_day_training.csv", index=False)
    registry = tmp_path / "model_registry.json"
    registry.write_text(json.dumps({"models": [
        {
            "crop": "potato", "forecast_horizon_days": 1,
            "eligible_market_variety_combinations": [
                {"Market": "Main Market", "Variety": "Jyoti"},
            ],
        },
        {
            "crop": "potato", "forecast_horizon_days": 7,
            "eligible_market_variety_combinations": [
                {"Market": "Main Market", "Variety": "Jyoti"},
            ],
        },
    ]}), encoding="utf-8")
    paths = [cleaned_path, feature_path, *sorted(training_dir.glob("*.csv"))]
    before = {path: path.read_bytes() for path in paths}
    return processed, features_dir, training_dir, registry, paths, before


def test_audit_traces_target_rows_split_cutoff_and_apmc_exclusion_without_writes(tmp_path):
    processed, features, training, registry, inputs, before = _write_inputs(tmp_path)
    series = [("potato", "Bara Bazar (Posta Bazar) APMC", "Jyoti")]

    audit = build_apmc_eligibility_audit(
        processed_dir=processed, features_dir=features, training_dir=training,
        registry_path=registry, series_combinations=series,
    )

    one_day = audit.loc[audit["Horizon_Days"].eq(1)].iloc[0]
    seven_day = audit.loc[audit["Horizon_Days"].eq(7)].iloc[0]
    assert one_day["Raw_Observations"] == 40
    assert one_day["Unique_Observation_Dates"] == 40
    assert one_day["Raw_First_Date"] == "2025-01-01"
    assert one_day["Raw_Latest_Date"] == "2025-02-09"
    assert one_day["Exact_Target_Matches"] == 39
    assert seven_day["Exact_Target_Matches"] == 33
    assert one_day["Feature_Generation_Rows"] == 40
    assert one_day["Current_Target_Dataset_Rows"] == 39
    assert one_day["Chronological_Training_Rows"] == 0
    assert one_day["Chronological_Validation_Rows"] > 0
    assert one_day["Chronological_Test_Rows"] > 0
    assert one_day["Rows_After_Chronological_Split"] == 39 - one_day["Purged_Validation_Rows"]
    assert one_day["Training_Threshold_Satisfied"] == False  # noqa: E712
    assert one_day["Model_Training_Rows_After_Eligibility"] == 0
    assert not one_day["Registry_Eligible"]
    assert "after the chronological training window" in one_day["Chronological_Split_Reason"]
    assert "explicitly excludes APMC" in one_day["Model_Eligibility_Reason"]
    assert all(path.read_bytes() == before[path] for path in inputs)


def test_audit_writes_csv_and_report_and_identifies_both_independent_causes(tmp_path):
    processed, features, training, registry, _, _ = _write_inputs(tmp_path)
    csv_output = tmp_path / "report/apmc.csv"
    text_output = tmp_path / "report/apmc.txt"

    audit = run_audit(
        processed_dir=processed, features_dir=features, training_dir=training,
        registry_path=registry, csv_path=csv_output, text_path=text_output,
        series_combinations=[("potato", "Bara Bazar (Posta Bazar) APMC", "Jyoti")],
    )

    assert len(audit) == 2
    assert csv_output.is_file() and text_output.is_file()
    content = text_output.read_text(encoding="utf-8")
    assert "zero chronological training rows" in content
    assert "intentionally excludes every market" in content
    assert "candidates for separate model" in content
