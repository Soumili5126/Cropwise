"""Offline tests for safe, repeatable mandi refresh processing."""
from datetime import date
import json
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from ml_engine.data_collection.refresh_pipeline import (
    _atomic_publish, refresh_mandi_data, refresh_lock,
)
from ml_engine.dataset_preparation.prepare_training_data import build_training_dataset
from ml_engine.features.engineer_features import engineer_features
from ml_engine.preprocessing.preprocess_mandi_data import OUTPUT_COLUMNS


def source_row(day="26/11/2026", modal="20", market="Market A", variety="Jyoti", **extra):
    record = {
        "Arrival_Date": day, "Commodity": "Potato", "Grade": "FAQ", "Market": market,
        "Variety": variety, "Min_Price": str(float(modal) - 2), "Modal_Price": str(modal),
        "Max_Price": str(float(modal) + 2), "State": "West Bengal", "District": "Kolkata",
    }
    record.update(extra)
    return record


class StubClient:
    def __init__(self, records=None, error=None):
        self.records = records or []
        self.error = error
        self.filters = []

    def iter_pages(self, filters=None):
        self.filters.append(filters)
        if self.error:
            raise self.error
        yield {"records": self.records}


def seed_existing_crop(processed: Path, crop: str, market: str | None = None):
    """Seed a coherent cleaned/feature pair for crops not refreshed by a test."""
    processed.mkdir(parents=True, exist_ok=True)
    rows = pd.DataFrame([{
        "Arrival_Date": f"2025-01-{index:02d}", "Market": market or f"{crop.title()} Market",
        "Commodity": crop.title(), "Variety": "Other", "Min_Price": 8 + index,
        "Modal_Price": 10 + index, "Max_Price": 12 + index, "Source_Record_Count": 1,
    } for index in range(1, 11)])
    rows.to_csv(processed / f"mandi_prices_{crop}_cleaned.csv", index=False)
    feature_dir = processed / "features"
    feature_dir.mkdir(exist_ok=True)
    engineer_features(rows).to_csv(feature_dir / f"mandi_prices_{crop}_features.csv", index=False)


def seed_training_sources(processed: Path):
    """Create a valid set of all six prior training files for preservation tests."""
    for crop in ("potato", "tomato", "onion"):
        seed_existing_crop(processed, crop)
        features_path = processed / "features" / f"mandi_prices_{crop}_features.csv"
        features = pd.read_csv(features_path)
        training_dir = processed / "training"
        training_dir.mkdir(exist_ok=True)
        for horizon in (1, 7):
            prepared, _ = build_training_dataset(features, horizon)
            prepared.to_csv(training_dir / f"{crop}_{horizon}_day_training.csv", index=False)


def run(tmp_path: Path, client, **kwargs):
    processed = tmp_path / "processed"
    seed_existing_crop(processed, "tomato")
    seed_existing_crop(processed, "onion")
    return refresh_mandi_data(
        ["potato"], 1, client=client, raw_dir=tmp_path / "raw",
        processed_dir=processed, end_date=date(2026, 11, 26), **kwargs,
    )


def test_successful_refresh_updates_clean_and_feature_outputs(tmp_path):
    result = run(tmp_path, StubClient([source_row()]))
    clean = tmp_path / "processed/mandi_prices_potato_cleaned.csv"
    feature = tmp_path / "processed/features/mandi_prices_potato_features.csv"
    assert result["status"] == "success"
    assert result["records_fetched"] == result["records_accepted"] == result["records_added"] == 1
    assert clean.exists() and feature.exists()
    assert list((tmp_path / "raw").glob("*.json")) and list((tmp_path / "raw").glob("*.csv"))
    assert result["crops"]["potato"]["latest_observation_date"] == "2026-11-26"
    assert result["training_dataset_preparation"]["status"] == "success"
    assert result["training_dataset_preparation"]["csvs_regenerated"] == 6
    assert all((tmp_path / "processed/training" / f"{crop}_{h}_day_training.csv").is_file()
               for crop in ("potato", "tomato", "onion") for h in (1, 7))


def test_complete_three_crop_refresh_publishes_all_six_horizons(tmp_path):
    class AllCropClient(StubClient):
        def iter_pages(self, filters=None):
            self.filters.append(filters)
            record = source_row(Commodity=filters["commodity"])
            yield {"records": [record]}

    result = refresh_mandi_data(
        ["potato", "tomato", "onion"], 1, client=AllCropClient(),
        raw_dir=tmp_path / "raw", processed_dir=tmp_path / "processed",
        end_date=date(2026, 11, 26),
    )
    assert result["status"] == "success"
    assert result["api_collection_status"] == "success"
    assert result["feature_generation"] == {
        "status": "success", "crops_generated": 3, "failed_crops": [],
    }
    assert result["training_dataset_preparation"]["csvs_regenerated"] == 6
    assert result["training_dataset_preparation"]["csvs_validated"] == 6
    assert len(result["files_updated"]) == 12


def test_date_window_uses_existing_exact_filter_and_configured_days(tmp_path):
    seed_existing_crop(tmp_path / "processed", "potato")
    seed_existing_crop(tmp_path / "processed", "tomato")
    seed_existing_crop(tmp_path / "processed", "onion")
    client = StubClient()
    result = refresh_mandi_data(
        ["potato"], 3, client=client, raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed", end_date=date(2026, 11, 26), dry_run=True,
    )
    assert result["status"] == "partial_success"
    assert [call["arrival_date"] for call in client.filters] == ["24/11/2026", "25/11/2026", "26/11/2026"]
    assert all(call["district"] == "Kolkata" for call in client.filters)


def test_rows_outside_kolkata_scope_and_excluded_onion_red_are_not_processed(tmp_path):
    seed_existing_crop(tmp_path / "processed", "tomato")
    seed_existing_crop(tmp_path / "processed", "onion")
    records = [
        source_row(),
        source_row(day="25/11/2026", District="Howrah"),
    ]
    # Exercise the Onion-specific exclusion independently of the potato request.
    onion = source_row(day="26/11/2026", variety="Red", Commodity="Onion")
    class OnionClient(StubClient):
        def iter_pages(self, filters=None):
            self.filters.append(filters)
            rows = [onion] if filters["commodity"] == "Onion" else records
            yield {"records": rows}

    result = refresh_mandi_data(
        ["potato", "onion"], 1, client=OnionClient(), raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed", end_date=date(2026, 11, 26),
    )
    potato = pd.read_csv(tmp_path / "processed/mandi_prices_potato_cleaned.csv")
    assert result["status"] == "partial_success"
    assert len(potato) == 1 and potato.iloc[0].Market == "Market A"
    # No new Onion rows pass FAQ/variety filters, so the earlier history is retained.
    assert len(pd.read_csv(tmp_path / "processed/mandi_prices_onion_cleaned.csv")) == 10


def test_mixed_crop_refresh_is_recorded_as_partial_success(tmp_path):
    seed_existing_crop(tmp_path / "processed", "tomato")
    seed_existing_crop(tmp_path / "processed", "onion")
    result = refresh_mandi_data(
        ["potato", "tomato"], 1, client=StubClient([source_row()]),
        raw_dir=tmp_path / "raw", processed_dir=tmp_path / "processed",
        end_date=date(2026, 11, 26),
    )
    assert result["status"] == "partial_success"
    assert result["crops"]["potato"]["records_processed"] == 1
    assert result["crops"]["tomato"]["records_processed"] == 0
    record = json.loads((tmp_path / "processed/refresh_history.jsonl").read_text().splitlines()[0])
    assert record["status"] == "partial_success"


def test_one_crop_api_failure_records_partial_success_and_preserves_other_crop(tmp_path):
    seed_training_sources(tmp_path / "processed")
    tomato_clean = tmp_path / "processed/mandi_prices_tomato_cleaned.csv"
    tomato_before = tomato_clean.read_bytes()
    training_before = {
        name: pd.read_csv(tmp_path / "processed/training" / name)
        for name in ("tomato_1_day_training.csv", "tomato_7_day_training.csv")
    }
    class OneCropFails(StubClient):
        def iter_pages(self, filters=None):
            if filters["commodity"] == "Tomato":
                raise TimeoutError("tomato endpoint unavailable")
            yield {"records": [source_row()]}

    result = refresh_mandi_data(
        ["potato", "tomato"], 1, client=OneCropFails(), raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed", end_date=date(2026, 11, 26),
    )
    assert result["status"] == "partial_success"
    assert "tomato: tomato endpoint unavailable" in result["errors"]
    assert (tmp_path / "processed/mandi_prices_potato_cleaned.csv").is_file()
    assert tomato_clean.read_bytes() == tomato_before
    assert result["training_dataset_preparation"]["csvs_regenerated"] == 6
    for name, content in training_before.items():
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "processed/training" / name), content)
    saved = json.loads((tmp_path / "processed/refresh_history.jsonl").read_text().splitlines()[0])
    assert saved["status"] == "partial_success"
    assert "tomato endpoint unavailable" in json.dumps(saved)


def test_empty_api_response_preserves_existing_files(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    path = processed / "mandi_prices_potato_cleaned.csv"
    pd.DataFrame([
        ["2025-01-01", "Market A", "Potato", "Jyoti", 8, 10, 12, 1],
    ], columns=OUTPUT_COLUMNS).to_csv(path, index=False)
    feature_dir = processed / "features"
    feature_dir.mkdir(exist_ok=True)
    engineer_features(pd.read_csv(path)).to_csv(
        feature_dir / "mandi_prices_potato_features.csv", index=False,
    )
    before = path.read_bytes()
    result = run(tmp_path, StubClient())
    assert result["status"] == "partial_success"
    assert path.read_bytes() == before
    assert "no valid observations" in result["warnings"][0]


def test_exact_duplicates_removed_and_conflicts_aggregated_by_existing_rule(tmp_path):
    row_a, row_b = source_row(modal="20"), source_row(modal="30")
    result = run(tmp_path, StubClient([row_a, row_a.copy(), row_b]))
    cleaned = pd.read_csv(tmp_path / "processed/mandi_prices_potato_cleaned.csv")
    assert result["exact_duplicates_removed"] == 1
    assert result["conflicting_observation_groups"] == 1
    assert result["records_added"] == 1
    assert len(cleaned) == 1
    assert cleaned.iloc[0].Modal_Price == 25
    assert cleaned.iloc[0].Source_Record_Count == 2


def test_idempotent_repeated_refresh_does_not_duplicate_or_drift(tmp_path):
    client = StubClient([
        source_row(day="25/11/2026", modal="20"),
        source_row(day="25/11/2026", modal="30"),
        source_row(day="26/11/2026", modal="22"),
    ])
    first = run(tmp_path, client)
    clean_path = tmp_path / "processed/mandi_prices_potato_cleaned.csv"
    train_path = tmp_path / "processed/training/potato_1_day_training.csv"
    before = pd.read_csv(clean_path)
    prepared_before = pd.read_csv(train_path)
    second = run(tmp_path, client)
    after = pd.read_csv(clean_path)
    prepared_after = pd.read_csv(train_path)
    pd.testing.assert_frame_equal(before, after)
    pd.testing.assert_frame_equal(prepared_before, prepared_after)
    assert first["records_added"] == 2 and second["records_added"] == 0
    assert len(after) == 2
    assert after.loc[after.Arrival_Date == "2026-11-25", "Modal_Price"].iloc[0] == 25
    assert after.loc[after.Arrival_Date == "2026-11-25", "Source_Record_Count"].iloc[0] == 2
    assert len(prepared_after) == 1 and prepared_after.target_price_1_day.iloc[0] == 22
    assert not prepared_after.duplicated(["Arrival_Date", "Commodity", "Market", "Variety"]).any()


def test_existing_history_and_market_variety_labels_are_preserved(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    seed_existing_crop(processed, "tomato")
    seed_existing_crop(processed, "onion")
    historical = pd.DataFrame([
        ["2025-01-01", "Market A", "Potato", "Jyoti", 8, 10, 12, 1],
        ["2025-01-01", "Market A APMC", "Potato", "Jyoti", 18, 20, 22, 1],
        ["2025-01-01", "Market A", "Potato", "Kufri", 28, 30, 32, 1],
    ], columns=OUTPUT_COLUMNS)
    historical.to_csv(processed / "mandi_prices_potato_cleaned.csv", index=False)
    result = run(tmp_path, StubClient([source_row(day="01/01/2025", market="Market A", variety="Jyoti")]))
    output = pd.read_csv(processed / "mandi_prices_potato_cleaned.csv")
    assert result["records_added"] == 0 and len(output) == 3
    assert set(output.Market) == {"Market A", "Market A APMC"}
    assert set(output.Variety) == {"Jyoti", "Kufri"}
    assert output.loc[output.Arrival_Date == "2025-01-01"].shape[0] == 3


def test_invalid_records_rejected_without_replacing_existing_output(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    path = processed / "mandi_prices_potato_cleaned.csv"
    path.write_text("known-good", encoding="utf-8")
    invalid = source_row()
    invalid["Modal_Price"] = "not-a-price"
    result = run(tmp_path, StubClient([invalid]))
    assert result["status"] == "failed"
    assert path.read_text(encoding="utf-8") == "known-good"


def test_api_failure_preserves_processed_outputs(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    path = processed / "mandi_prices_potato_cleaned.csv"
    path.write_text("known-good", encoding="utf-8")
    result = run(tmp_path, StubClient(error=TimeoutError("upstream unavailable")))
    assert result["status"] == "failed"
    assert "upstream unavailable" in result["errors"][0]
    assert path.read_text(encoding="utf-8") == "known-good"


def test_refresh_history_redacts_credentials_from_errors(tmp_path):
    secret = "test-api-key-should-not-appear"
    client = StubClient(error=RuntimeError(f"request failed with ?api-key={secret}"))
    client.config = type("Config", (), {"api_key": secret})()
    result = run(tmp_path, client)
    history = (tmp_path / "processed/refresh_history.jsonl").read_text()
    assert result["status"] == "failed"
    assert secret not in history
    assert secret not in json.dumps(result)
    assert "[REDACTED]" in history


def test_overlapping_refresh_is_rejected_by_process_lock(tmp_path):
    processed = tmp_path / "processed"
    with refresh_lock(processed / ".refresh.lock"):
        result = refresh_mandi_data(
            ["potato"], 1, client=StubClient(), raw_dir=tmp_path / "raw",
            processed_dir=processed, end_date=date(2026, 11, 26),
        )
    assert result["status"] == "failed"
    assert "already running" in result["errors"][0]


def test_dry_run_does_not_write_processed_or_raw_exports(tmp_path):
    result = run(tmp_path, StubClient([source_row()]), dry_run=True)
    assert result["status"] == "success"
    assert not (tmp_path / "raw").exists()
    assert not (tmp_path / "processed/mandi_prices_potato_cleaned.csv").exists()
    assert not (tmp_path / "processed/features/mandi_prices_potato_features.csv").exists()


def test_failed_feature_generation_preserves_existing_outputs(tmp_path, monkeypatch):
    seed_training_sources(tmp_path / "processed")
    processed = tmp_path / "processed"
    features = processed / "features"
    features.mkdir(parents=True, exist_ok=True)
    clean = processed / "mandi_prices_potato_cleaned.csv"
    feature = features / "mandi_prices_potato_features.csv"
    clean_before, feature_before = clean.read_bytes(), feature.read_bytes()
    monkeypatch.setattr(
        "ml_engine.data_collection.refresh_pipeline.engineer_features",
        Mock(side_effect=ValueError("feature stage failed")),
    )
    result = run(tmp_path, StubClient([source_row()]))
    assert result["status"] == "failed"
    assert result["api_collection_status"] == "success"
    assert clean.read_bytes() == clean_before
    assert feature.read_bytes() == feature_before
    assert result["feature_generation"]["status"] == "failed"
    assert result["training_dataset_preparation"]["status"] == "not_run"


def test_refresh_history_is_structured_and_excludes_credentials(tmp_path):
    run(tmp_path, StubClient([source_row()]))
    record = json.loads((tmp_path / "processed/refresh_history.jsonl").read_text().splitlines()[0])
    assert {"started_at", "ended_at", "status", "commodities", "records_fetched", "records_added", "errors"} <= set(record)
    assert {"duration_seconds", "records_rejected", "records_processed"} <= set(record)
    assert "api_key" not in json.dumps(record).casefold()


def test_refresh_records_duplicate_rejected_processed_and_per_crop_counts(tmp_path):
    valid = source_row()
    invalid = source_row(day="25/11/2026", Grade="B")
    result = run(tmp_path, StubClient([valid, valid.copy(), invalid]))
    assert result["records_fetched"] == 3
    assert result["exact_duplicates_removed"] == 1
    assert result["records_accepted"] == 1
    assert result["records_rejected"] == 1
    assert result["records_processed"] == 1
    assert result["crops"]["potato"]["records_processed"] == 1


def test_refresh_history_redacts_bearer_and_named_secrets(tmp_path):
    secret = "very-secret-value"
    client = StubClient(error=RuntimeError(f"failed Bearer {secret} password={secret}"))
    run(tmp_path, client)
    content = (tmp_path / "processed/refresh_history.jsonl").read_text()
    assert secret not in content


def test_training_preparation_failure_preserves_all_published_files(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    seed_training_sources(processed)
    previous = {
        path.relative_to(processed): path.read_bytes()
        for path in processed.rglob("*.csv")
    }
    monkeypatch.setattr(
        "ml_engine.data_collection.refresh_pipeline.build_training_dataset",
        Mock(side_effect=ValueError("target generation failed")),
    )
    result = run(tmp_path, StubClient([source_row()]))
    assert result["status"] == "failed"
    assert result["api_collection_status"] == "success"
    assert result["training_dataset_preparation"]["status"] == "failed"
    assert result["training_dataset_preparation"]["validation_failures"] == 1
    assert all((processed / path).read_bytes() == content for path, content in previous.items())


def test_prepublication_validation_failure_preserves_previous_files(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    seed_training_sources(processed)
    training_before = {
        path.name: path.read_bytes()
        for path in (processed / "training").glob("*_day_training.csv")
    }
    monkeypatch.setattr(
        "ml_engine.data_collection.refresh_pipeline._audit_target_alignment",
        Mock(return_value=(1, 0)),
    )
    result = run(tmp_path, StubClient([source_row()]))
    assert result["training_dataset_preparation"]["status"] == "failed"
    assert "target mismatches=1" in result["training_dataset_preparation"]["failed_crop_horizons"][0]["error"]
    assert all((processed / "training" / name).read_bytes() == content
               for name, content in training_before.items())
    assert not (processed / "mandi_prices_potato_cleaned.csv").is_file() or pd.read_csv(
        processed / "mandi_prices_potato_cleaned.csv"
    ).Arrival_Date.max() == "2025-01-10"


def test_atomic_publish_rolls_back_when_a_replace_fails(tmp_path, monkeypatch):
    import ml_engine.data_collection.atomic_publish as atomic_publish

    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    first.write_text("old-first", encoding="utf-8")
    second.write_text("old-second", encoding="utf-8")
    original_replace = atomic_publish.os.replace
    failed_once = False

    def replace_once(source, destination):
        nonlocal failed_once
        if Path(destination) == second and not failed_once:
            failed_once = True
            raise OSError("simulated publish failure")
        return original_replace(source, destination)

    monkeypatch.setattr(atomic_publish.os, "replace", replace_once)
    with pytest.raises(OSError, match="simulated publish failure"):
        _atomic_publish({
            first: pd.DataFrame({"value": [1]}),
            second: pd.DataFrame({"value": [2]}),
        })
    assert first.read_text(encoding="utf-8") == "old-first"
    assert second.read_text(encoding="utf-8") == "old-second"


def test_refresh_preserves_apmc_and_non_apmc_labels_in_training_targets(tmp_path):
    rows = []
    for market, modal in (("Market A", "20"), ("Market A APMC", "40")):
        rows.extend([
            source_row(day="25/11/2026", market=market, modal=modal),
            source_row(day="26/11/2026", market=market, modal=str(int(modal) + 1)),
        ])
    result = run(tmp_path, StubClient(rows))
    prepared = pd.read_csv(tmp_path / "processed/training/potato_1_day_training.csv")
    assert result["training_dataset_preparation"]["status"] == "success"
    assert set(prepared["Market"]) == {"Market A", "Market A APMC"}
    assert not prepared.duplicated(["Arrival_Date", "Commodity", "Market", "Variety"]).any()
