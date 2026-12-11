import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from ml_engine.agriculture.nadia_supply_weather import (
    align_arrivals,
    fetch_month,
    investigate_large_events,
    normalize_arrivals,
    select_asof_weather_forecasts,
)


def _arrival(**overrides):
    row = {
        "t": "2024-01-02", "state": "West Bengal", "district_name": "Nadia",
        "market_name": "Kalyani", "market_id": 1, "cmdty": "Onion", "qty": 12,
    }
    return {**row, **overrides}


def _price(**overrides):
    row = {"Arrival_Date": "02/01/2024", "Market": "Kalyani", "Variety": "Nasik",
           "Modal_Price": "100", "Min_Price": "90", "Max_Price": "110"}
    return {**row, **overrides}


def test_arrival_normalization_preserves_unknown_units_and_missing_as_missing():
    frame = normalize_arrivals([_arrival(), _arrival(qty=None), _arrival(qty=-2)])
    assert frame.loc[0, "arrival_quantity"] == 12
    assert pd.isna(frame.loc[1, "arrival_quantity"])
    assert frame.loc[2, "arrival_quantity"] == -2
    assert frame.loc[1, "quality_status"] == "invalid_or_missing_quantity"
    assert frame.loc[2, "quality_status"] == "invalid_or_missing_quantity"
    assert frame.loc[0, "arrival_unit"] is None
    assert frame.loc[0, "unit_status"].startswith("unit_not_returned")
    assert frame.loc[0, "observation_date"] == "2024-01-02"


def test_exact_market_date_alignment_does_not_fuzzy_match_or_broadcast_variety():
    arrivals = normalize_arrivals([_arrival()])
    prices = pd.DataFrame([_price(), _price(Variety="Other"), _price(Market="Kalyani APMC")])
    result = align_arrivals(arrivals, prices)
    assert result.iloc[0].alignment_status == "market_date_match_variety_unavailable"
    assert result.iloc[0].exact_varieties_with_valid_price == 2
    assert result.iloc[0].variety_match_status == "not_possible_arrival_source_has_no_variety_dimension"
    assert not result.iloc[0].quantity_reused_across_price_varieties
    assert "Kalyani APMC" != arrivals.iloc[0].market_exact


def test_missing_arrival_is_not_created_as_zero_and_duplicate_price_conflict_is_excluded():
    arrivals = normalize_arrivals([_arrival(t="2024-01-03")])
    prices = pd.DataFrame([_price(), _price(Modal_Price="101")])
    result = align_arrivals(arrivals, prices)
    assert result.iloc[0].alignment_status == "no_exact_market_date_price_match"
    assert pd.isna(result.iloc[0].arrival_quantity) is False
    assert pd.isna(result.iloc[0].exact_price_records)
    missing = normalize_arrivals([_arrival(qty=None)])
    assert pd.isna(missing.iloc[0].arrival_quantity)
    assert missing.iloc[0].quality_status == "invalid_or_missing_quantity"


def test_asof_weather_requires_forecast_and_excludes_issue_time_future_runs():
    frame = pd.DataFrame({"dataset_type": ["forecast", "forecast"],
                          "issued_at_utc": ["2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z"],
                          "value": [4, 99]})
    selected = select_asof_weather_forecasts(frame, "2024-01-01T12:00:00Z")
    assert selected.value.tolist() == [4]
    with pytest.raises(ValueError, match="cannot be treated as forecasts"):
        select_asof_weather_forecasts(pd.DataFrame({"dataset_type": ["historical"], "issued_at_utc": ["2024-01-01T00:00:00Z"]}), "2024-01-02")


def test_event_arrival_audit_excludes_same_day_and_future_arrivals(tmp_path):
    experiments = tmp_path / "experiments"
    experiments.mkdir()
    pd.DataFrame([{
        "large_movement_20pct": True, "issue_date": "2024-01-10", "target_date": "2024-01-17",
        "market": "Kalyani", "variety": "Nasik", "horizon_days": 7, "actual_price_change": 25,
    }]).to_csv(experiments / "error_analysis.csv", index=False)
    arrivals = pd.DataFrame([
        {"market_exact": "Kalyani", "observation_date": "2024-01-02", "arrival_quantity": 10, "quality_status": "valid_quantity", "arrival_unit": ""},
        {"market_exact": "Kalyani", "observation_date": "2024-01-09", "arrival_quantity": 15, "quality_status": "valid_quantity", "arrival_unit": ""},
        {"market_exact": "Kalyani", "observation_date": "2024-01-10", "arrival_quantity": 999, "quality_status": "valid_quantity", "arrival_unit": ""},
        {"market_exact": "Kalyani", "observation_date": "2024-01-12", "arrival_quantity": 1000, "quality_status": "valid_quantity", "arrival_unit": ""},
    ])
    event = investigate_large_events(tmp_path, arrivals).iloc[0]
    assert event.latest_prior_arrival_date == "2024-01-09"
    assert event.latest_prior_arrival_quantity == 15
    assert event.source_availability_caveat.startswith("API collection timestamp is retrospective")


def test_failed_arrival_collection_does_not_publish_a_snapshot(tmp_path):
    class FailedResponse:
        status_code = 503
        def raise_for_status(self):
            raise requests.HTTPError("service unavailable")

    class Session:
        def post(self, *args, **kwargs):
            return FailedResponse()

    output = tmp_path / "raw"
    with pytest.raises(requests.HTTPError):
        fetch_month(date(2024, 1, 1), date(2024, 1, 31), session=Session(), output_dir=output, sleep_seconds=0)
    assert list(output.glob("*.json")) == []


def test_nadia_weather_mapping_stays_unmapped_without_verified_geometry():
    mapping_path = Path("research/west_bengal/pilots/nadia_onion/weather_mapping_investigation.json")
    mapping = json.loads(mapping_path.read_text())
    assert mapping["status"] == "unmapped"
    assert mapping["coordinates"] is None
    assert mapping["production_location_separate_from_market"] is True
    assert mapping["market_locations_used_as_weather_proxies"] is False
