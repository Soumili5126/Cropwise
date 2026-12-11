import json
from pathlib import Path

import pandas as pd
import pytest

from ml_engine.agriculture.geography_audit import (
    GeographyAuditError,
    build_geography_assessment,
    _read_sampled_market_series,
    write_geography_assessment,
)
from ml_engine.agriculture import market_source_snapshot
from ml_engine.data_collection.config import APIConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GEOGRAPHY = PROJECT_ROOT / "research/west_bengal/geography.json"
PRODUCTION = PROJECT_ROOT / "research/west_bengal/district_crop_production.csv"


def write_price_files(processed: Path, rows: list[dict]):
    processed.mkdir(parents=True)
    for crop in ("potato", "tomato", "onion"):
        crop_rows = [row for row in rows if row["Commodity"].casefold() == crop]
        pd.DataFrame(crop_rows, columns=[
            "Arrival_Date", "Commodity", "Market", "Variety", "Min_Price",
            "Modal_Price", "Max_Price", "Source_Record_Count",
        ]).to_csv(processed / f"mandi_prices_{crop}_cleaned.csv", index=False)


def test_assessment_reports_official_production_and_local_price_coverage_separately(tmp_path):
    processed = tmp_path / "processed"
    raw = tmp_path / "raw"
    rows = [
        {
            "Arrival_Date": "2026-11-14", "Commodity": "Potato",
            "Market": "Bara Bazar (Posta Bazar) APMC", "Variety": "Jyoti",
            "Min_Price": 90, "Modal_Price": 100, "Max_Price": 110, "Source_Record_Count": 1,
        },
        {
            "Arrival_Date": "2026-11-14", "Commodity": "Potato",
            "Market": "Bara Bazar (Posta Bazar)", "Variety": "Jyoti",
            "Min_Price": 90, "Modal_Price": 100, "Max_Price": 110, "Source_Record_Count": 1,
        },
    ]
    write_price_files(processed, rows)
    raw.mkdir()
    pd.DataFrame([
        {"Commodity": "Potato", "Market": "Bara Bazar (Posta Bazar) APMC", "District": "Kolkata", "State": "West Bengal"},
        {"Commodity": "Potato", "Market": "Bara Bazar (Posta Bazar)", "District": "Kolkata", "State": "West Bengal"},
    ]).to_csv(raw / "mandi_prices_potato_source.csv", index=False)
    weather = tmp_path / "weather.csv"
    pd.DataFrame([{
        "location_id": "kolkata_city_reference", "district": "Kolkata",
        "observation_date": "2026-11-14", "state": "West Bengal",
    }]).to_csv(weather, index=False)

    reports = build_geography_assessment(
        as_of_date=pd.Timestamp("2026-12-09").date(),
        geography_path=GEOGRAPHY,
        production_path=PRODUCTION,
        processed_dir=processed,
        raw_dir=raw,
        weather_path=weather,
        market_source_index_path=tmp_path / "no_source_snapshot.json",
    )

    markets = reports["district_market_coverage"]
    assert set(markets["market"]) == {
        "Bara Bazar (Posta Bazar) APMC",
        "Bara Bazar (Posta Bazar)",
    }
    assert set(markets["district"]) == {"Kolkata"}
    assert not markets["market_arrivals_available"].any()
    assert not markets["history_continuity_verified"].any()
    candidates = reports["district_readiness"]
    assert len(candidates) == 12
    assert candidates["research_candidate"].all()
    assert not candidates["eligible_for_forecasting"].any()
    assert not candidates["potentially_suitable_for_experimentation"].any()
    assert not candidates["market_to_production_region_mapping_verified"].any()
    assert not candidates["weather_location_available"].any()
    assert candidates.loc[candidates["crop"].eq("tomato"), "production_data_available_locally"].all()
    assert not candidates.loc[candidates["crop"].eq("potato"), "production_data_available_locally"].any()


def test_production_audit_flags_source_anomaly_and_weather_keeps_kolkata_separate(tmp_path):
    processed = tmp_path / "processed"
    write_price_files(processed, [])
    weather_file = tmp_path / "weather.csv"
    pd.DataFrame([{
        "location_id": "kolkata_city_reference", "district": "Kolkata",
        "observation_date": "2026-11-14", "state": "West Bengal",
    }]).to_csv(weather_file, index=False)
    reports = build_geography_assessment(
        as_of_date=pd.Timestamp("2026-12-09").date(),
        geography_path=GEOGRAPHY,
        production_path=PRODUCTION,
        processed_dir=processed,
        raw_dir=tmp_path / "no_raw",
        weather_path=weather_file,
        market_source_index_path=tmp_path / "no_source_snapshot.json",
    )
    production = reports["district_crop_production_availability"]
    cooch = production.loc[
        production["district"].eq("Cooch Behar") & production["crop"].eq("tomato")
    ].iloc[0]
    assert cooch["production_data_quality_status"] == "review_required"
    assert cooch["available_estimate_years"] == "2021-22;2022-23"
    assert production.loc[production["crop"].eq("potato"), "local_production_values_available"].eq(False).all()
    weather = reports["weather_location_coverage"]
    assert weather.loc[weather["district"].eq("Kolkata"), "weather_locations"].iloc[0] == "kolkata_city_reference"
    assert weather.loc[weather["district"].eq("Kolkata"), "weather_location_mapping_status"].iloc[0].startswith(
        "existing_observation_location"
    )


def test_assessment_rejects_invalid_price_range_and_writes_csv_reports(tmp_path):
    processed = tmp_path / "processed"
    write_price_files(processed, [{
        "Arrival_Date": "2026-11-14", "Commodity": "Potato",
        "Market": "Exact Market", "Variety": "Jyoti",
        "Min_Price": 120, "Modal_Price": 100, "Max_Price": 110, "Source_Record_Count": 1,
    }])
    with pytest.raises(GeographyAuditError, match="min <= modal <= max"):
        build_geography_assessment(
            geography_path=GEOGRAPHY, production_path=PRODUCTION,
            processed_dir=processed, raw_dir=tmp_path / "raw",
            weather_path=tmp_path / "weather.csv",
            market_source_index_path=tmp_path / "no_source_snapshot.json",
        )

    clean_processed = tmp_path / "clean_processed"
    write_price_files(clean_processed, [])
    reports = build_geography_assessment(
        geography_path=GEOGRAPHY, production_path=PRODUCTION,
        processed_dir=clean_processed, raw_dir=tmp_path / "raw",
        weather_path=tmp_path / "weather.csv",
        market_source_index_path=tmp_path / "no_source_snapshot.json",
    )
    outputs = write_geography_assessment(reports, tmp_path / "out")
    assert len(outputs) == 7
    assert all(path.is_file() for path in outputs)


def test_upstream_market_snapshot_is_not_mistaken_for_local_training_history(tmp_path):
    processed = tmp_path / "processed"
    write_price_files(processed, [])
    index = tmp_path / "source_index.json"
    index.write_text(json.dumps({"snapshots": [{
        "district": "Hooghly", "crop": "potato", "source_total_rows_for_filter": 28756,
        "latest_available_date_in_sample": "2026-10-30",
        "exact_market_labels_in_latest_sample": "Champadanga;Champadanga APMC",
        "query_status": "records_found",
    }]}), encoding="utf-8")
    reports = build_geography_assessment(
        geography_path=GEOGRAPHY, production_path=PRODUCTION,
        processed_dir=processed, raw_dir=tmp_path / "raw",
        weather_path=tmp_path / "weather.csv",
        market_source_index_path=index,
    )
    row = reports["district_readiness"].loc[
        reports["district_readiness"]["district"].eq("Hooghly")
        & reports["district_readiness"]["crop"].eq("potato")
    ].iloc[0]
    assert row["upstream_market_price_data_available"]
    assert row["upstream_source_record_count"] == 28756
    assert not row["market_price_data_available"]
    assert not row["eligible_for_forecasting"]
    assert "not part of the local processed training data" in row["readiness_reason"]
    upstream = reports["district_market_source_coverage"].iloc[0]
    assert upstream["exact_market_labels_in_latest_sample"] == "Champadanga;Champadanga APMC"


def test_candidate_market_snapshot_uses_bounded_pages_and_keeps_api_labels(tmp_path, monkeypatch):
    class FakeClient:
        def __init__(self, config):
            self.calls = []

        def fetch_page(self, offset, limit, filters):
            self.calls.append((offset, limit, filters))
            if offset == 0 and limit == 1:
                return {"total": 2, "records": [{"Arrival_Date": "01/01/2020", "Market": "Old Exact"}]}
            return {
                "records": [
                    {"Arrival_Date": "01/12/2026", "Market": "Exact Market APMC", "Variety": "Jyoti"},
                    {"Arrival_Date": "02/12/2026", "Market": "Exact Market", "Variety": "Jyoti"},
                ]
            }

    monkeypatch.setattr(market_source_snapshot, "DataGovAPIClient", FakeClient)
    rows = market_source_snapshot.collect_candidate_market_snapshots(
        config=APIConfig(api_key="unused-in-test"),
        geography_path=GEOGRAPHY,
        output_dir=tmp_path,
        max_workers=2,
    )
    assert len(rows) == 12
    assert all(row["query_status"] == "records_found" for row in rows)
    assert all(row["latest_available_date_in_sample"] == "2026-12-02" for row in rows)
    assert all(row["exact_market_labels_in_latest_sample"] == "Exact Market;Exact Market APMC" for row in rows)
    snapshot = json.loads((tmp_path / "potato_hooghly.json").read_text(encoding="utf-8"))
    assert snapshot["source_total_rows_for_filter"] == 2
    assert snapshot["latest_sample_limit"] == 100
    assert len(snapshot["latest_sample_records"]) == 2
    assert "api-key" not in json.dumps(snapshot)
    series = _read_sampled_market_series(tmp_path / "candidate_market_query_index.json")
    potato = series.loc[series["crop"].eq("potato") & series["district"].eq("Hooghly")]
    assert set(potato["market"]) == {"Exact Market", "Exact Market APMC"}
    assert potato["sampled_market_variety_observations"].eq(1).all()
    assert potato["sample_modal_price_low"].isna().all()
    assert not potato["full_series_continuity_verified"].any()
