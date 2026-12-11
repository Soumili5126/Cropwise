from datetime import date, timedelta
import json

import pandas as pd

from ml_engine.evaluation.model_readiness_tracking import (
    build_model_readiness_report, compare_readiness_snapshots,
)
from ml_engine.features.engineer_features import engineer_features
from ml_engine.dataset_preparation.prepare_training_data import build_training_dataset


def _series(crop, market, variety, start, count, price_start):
    return [{
        "Arrival_Date": start + timedelta(days=index), "Commodity": crop.title(),
        "Market": market, "Variety": variety, "Min_Price": price_start + index - 5,
        "Modal_Price": price_start + index, "Max_Price": price_start + index + 5,
        "Source_Record_Count": 1,
    } for index in range(count)]


def _write_inputs(root, as_of):
    processed = root / "processed"
    features_dir = processed / "features"
    training_dir = processed / "training"
    features_dir.mkdir(parents=True)
    training_dir.mkdir()
    rows = []
    for crop in ("potato", "tomato", "onion"):
        rows.extend(_series(crop, "Market A", "Jyoti", date(2026, 1, 1), 310, 100))
        rows.extend(_series(crop, "Market A APMC", "Jyoti", as_of - timedelta(days=69), 70, 200))
        rows.extend(_series(crop, "Market B", "Other", as_of - timedelta(days=219), 120, 300))
    full = pd.DataFrame(rows)
    for crop in ("potato", "tomato", "onion"):
        crop_data = full.loc[full.Commodity.eq(crop.title())].copy()
        crop_data.to_csv(processed / f"mandi_prices_{crop}_cleaned.csv", index=False)
        feature_data = engineer_features(crop_data)
        feature_data.to_csv(features_dir / f"mandi_prices_{crop}_features.csv", index=False)
        for horizon in (1, 7):
            prepared, _ = build_training_dataset(feature_data, horizon)
            prepared.to_csv(training_dir / f"{crop}_{horizon}_day_training.csv", index=False)
    registry = root / "model_registry.json"
    registry.write_text(json.dumps({"models": [{
        "crop": "potato", "forecast_horizon_days": 1, "selected_algorithm": "persistence",
        "eligible_market_variety_combinations": [{"Market": "Market A", "Variety": "Jyoti"}],
    }]}), encoding="utf-8")
    return processed, features_dir, training_dir, registry


def test_readiness_counts_targets_splits_freshness_and_exact_labels(tmp_path):
    as_of = date(2026, 11, 27)
    processed, features_dir, training_dir, registry = _write_inputs(tmp_path, as_of)
    result, summary = build_model_readiness_report(
        processed_dir=processed, features_dir=features_dir, training_dir=training_dir,
        registry_path=registry, as_of_date=as_of, freshness_threshold_days=30,
    )
    assert len(result) == 18
    potato_main = result.loc[
        result.Crop.eq("potato") & result.Market.eq("Market A") & result.Horizon_Days.eq(1)
    ].iloc[0]
    assert potato_main.Readiness_Status == "Already represented in the production model registry"
    assert potato_main.Target_Date_Matches_Feature_History
    assert potato_main.Valid_1_Day_Targets > potato_main.Valid_7_Day_Targets
    assert potato_main.Horizon_Embargo_Passed
    assert potato_main.Same_Date_Grouping_Passed
    assert potato_main.Train_Rows >= 30
    assert potato_main.Validation_Rows >= 30
    assert potato_main.Test_Rows >= 30

    tomato_main_1 = result.loc[
        result.Crop.eq("tomato") & result.Market.eq("Market A") & result.Horizon_Days.eq(1)
    ].iloc[0]
    tomato_main_7 = result.loc[
        result.Crop.eq("tomato") & result.Market.eq("Market A") & result.Horizon_Days.eq(7)
    ].iloc[0]
    assert tomato_main_1.Readiness_Status == "Eligible for experimental evaluation"
    assert tomato_main_7.Train_Rows >= 30
    assert tomato_main_7.Validation_Rows >= 30
    assert tomato_main_7.Test_Rows >= 30

    apmc = result.loc[
        result.Crop.eq("potato") & result.Market.eq("Market A APMC") & result.Horizon_Days.eq(1)
    ].iloc[0]
    assert apmc.Market == "Market A APMC"
    assert apmc.Freshness_Status == "fresh"
    assert apmc.Readiness_Status == "Not eligible – insufficient observations" or apmc.Readiness_Status == "Not eligible – insufficient validation or test rows"

    stale = result.loc[
        result.Crop.eq("onion") & result.Market.eq("Market B") & result.Horizon_Days.eq(1)
    ].iloc[0]
    assert stale.Freshness_Status == "stale"
    assert stale.Readiness_Status == "Not eligible – stale data"
    assert summary["fresh_series"] == 6
    assert summary["stale_series"] == 3


def test_progress_comparison_uses_exact_keys_and_reports_status_transitions():
    keys = {"Crop": "tomato", "Market": "Market A APMC", "Variety": "Other", "Horizon_Days": 1}
    previous = pd.DataFrame([{
        **keys, "Total_Observations": 80, "Readiness_Status": "Not eligible – stale data",
        "Freshness_Status": "stale",
    }])
    current = pd.DataFrame([{
        **keys, "Total_Observations": 110, "Readiness_Status": "Eligible for experimental evaluation",
        "Freshness_Status": "fresh",
    }])
    progress = compare_readiness_snapshots(current, previous)
    assert progress["available"]
    change = progress["changes"][0]
    assert change["Observations_Added"] == 30
    assert change["Newly_Eligible"]
    assert change["Recovered_From_Stale"]
    assert not change["Became_Stale"]

    assert not compare_readiness_snapshots(current, None)["available"]
