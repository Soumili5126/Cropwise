"""Weather collection and feature tests use no live network or synthetic observations."""

from datetime import date, datetime, timezone
import json
from pathlib import Path

import pandas as pd
import pytest
import requests

from ml_engine.evaluation.weather_price_experiment import analyze_weather_price_correlations
from ml_engine.weather.client import NASAPowerClient, NASA_POWER_PARAMETERS
from ml_engine.weather.collector import collect_weather, load_locations
from ml_engine.weather.errors import WeatherAPIError, WeatherValidationError
from ml_engine.weather.features import build_past_weather_features
from ml_engine.weather.schemas import WeatherLocation
from ml_engine.weather.validation import build_weather_quality_report, normalize_power_payload


def location():
    return WeatherLocation(
        "kolkata_reference", "Kolkata reference", "West Bengal", "Kolkata",
        "weather_observation_location", 22.5726, 88.3639,
    )


def power_payload(days=("20261201", "20261202", "20261203")):
    values = {
        "PRECTOTCORR": [1.0, 2.0, 3.0], "T2M": [22.0, 23.0, 24.0],
        "T2M_MIN": [17.0, 18.0, 19.0], "T2M_MAX": [28.0, 29.0, 30.0],
        "RH2M": [60.0, 61.0, 62.0], "WS10M": [2.0, 3.0, 4.0],
    }
    units = {"PRECTOTCORR": "mm/day", "T2M": "C", "T2M_MIN": "C", "T2M_MAX": "C", "RH2M": "%", "WS10M": "m/s"}
    return {
        "type": "Feature", "geometry": {"type": "Point", "coordinates": [88.364, 22.573, 7.35]},
        "properties": {"parameter": {
            key: {day: values[key][index] for index, day in enumerate(days)}
            for key in NASA_POWER_PARAMETERS
        }},
        "header": {"fill_value": -999.0, "start": days[0], "end": days[-1], "api": {"version": "v-test"}},
        "parameters": {key: {"units": units[key]} for key in NASA_POWER_PARAMETERS},
    }


class FakeResponse:
    ok = True
    status_code = 200

    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


def test_location_catalog_keeps_city_reference_unlinked_from_markets_and_regions():
    item = load_locations()["kolkata_city_reference"]
    assert item.district == "Kolkata"
    assert item.location_type == "weather_observation_location"
    assert item.related_market_ids == ()
    assert item.related_production_region_ids == ()


def test_client_builds_authenticated_free_daily_request_and_accepts_live_shape():
    session = FakeSession(FakeResponse(power_payload()))
    client = NASAPowerClient(session=session)
    result = client.fetch_daily(location(), date(2026, 12, 1), date(2026, 12, 3))
    params = session.calls[0][1]["params"]
    assert params["parameters"] == ",".join(NASA_POWER_PARAMETERS)
    assert params["time-standard"] == "UTC"
    assert params["start"] == "20261201"
    assert result["header"]["api"]["version"] == "v-test"


def test_missing_power_values_remain_missing_and_measurement_ranges_are_flagged():
    payload = power_payload()
    payload["properties"]["parameter"]["PRECTOTCORR"]["20261202"] = -999
    payload["properties"]["parameter"]["T2M"]["20261203"] = 90.0
    frame = normalize_power_payload(
        payload, location(), datetime(2026, 12, 4, tzinfo=timezone.utc),
    )
    assert pd.isna(frame.loc[1, "rainfall_mm"])
    assert frame.loc[1, "quality_status"] == "partial"
    assert frame.loc[2, "quality_status"] == "invalid"
    assert "temperature_mean_c_outside_valid_range" in frame.loc[2, "quality_flags"]


def test_unit_mismatch_and_missing_weather_variable_are_rejected():
    payload = power_payload()
    del payload["properties"]["parameter"]["RH2M"]
    with pytest.raises(WeatherValidationError, match="missing daily parameter"):
        normalize_power_payload(payload, location())
    payload = power_payload()
    payload["parameters"]["T2M"]["units"] = "F"
    with pytest.raises(WeatherValidationError, match="unit mismatch"):
        normalize_power_payload(payload, location())


def test_quality_report_detects_missing_dates_duplicates_and_stale_data():
    frame = normalize_power_payload(power_payload(("20261201", "20261203")), location())
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    _, summary = build_weather_quality_report(
        frame, date(2026, 12, 1), date(2026, 12, 4), location(), as_of=date(2026, 12, 20),
    )
    assert summary["duplicate_location_date_rows"] == 1
    assert summary["missing_dates"] == "2026-12-02;2026-12-04"
    assert summary["freshness_status"] == "stale"


def test_collection_publishes_separate_weather_history_and_raw_snapshot(tmp_path):
    class StubClient:
        def fetch_daily(self, selected_location, start_date, end_date):
            return power_payload()

    result = collect_weather(
        location(), date(2026, 12, 1), date(2026, 12, 3), client=StubClient(),
        weather_root=tmp_path, as_of=date(2026, 12, 4),
    )
    data = pd.read_csv(tmp_path / "processed/weather_observations.csv")
    report = pd.read_csv(tmp_path / "processed/weather_collection_quality.csv")
    assert len(data) == 3
    assert set(data["weather_source"]) == {"NASA POWER"}
    assert set(data["source_dataset"]) == {"POWER daily meteorological analysis/reanalysis"}
    assert result["missing_date_count"] == 0
    assert len(report) == 1
    assert len(list((tmp_path / "raw").glob("*.json"))) == 1


def test_collection_rolls_back_processed_files_when_publication_fails(tmp_path, monkeypatch):
    import ml_engine.data_collection.atomic_publish as atomic_publish

    processed = tmp_path / "processed"
    processed.mkdir()
    data_path = processed / "weather_observations.csv"
    report_path = processed / "weather_collection_quality.csv"
    data_path.write_text("old observations", encoding="utf-8")
    report_path.write_text("old report", encoding="utf-8")
    original_replace = atomic_publish.os.replace
    failed = False

    def fail_second_once(source, destination):
        nonlocal failed
        if Path(destination) == report_path and not failed:
            failed = True
            raise OSError("simulated interruption")
        return original_replace(source, destination)

    monkeypatch.setattr(atomic_publish.os, "replace", fail_second_once)

    class StubClient:
        def fetch_daily(self, selected_location, start_date, end_date):
            return power_payload()

    with pytest.raises(Exception, match="safely published"):
        collect_weather(
            location(), date(2026, 12, 1), date(2026, 12, 3), client=StubClient(), weather_root=tmp_path,
        )
    assert data_path.read_text(encoding="utf-8") == "old observations"
    assert report_path.read_text(encoding="utf-8") == "old report"
    assert not list(processed.glob("*.tmp"))


def test_weather_features_require_past_observations_available_by_issue_time():
    frame = normalize_power_payload(power_payload(), location(), datetime(2026, 12, 4, tzinfo=timezone.utc))
    frame.loc[0, "available_at_utc"] = "2026-12-05T00:00:00+00:00"
    frame.loc[1, "available_at_utc"] = "2026-12-04T10:00:00+00:00"
    frame.loc[2, "available_at_utc"] = "2026-12-03T10:00:00+00:00"
    # Same-day observation is withheld even when its retrieval timestamp predates the issue.
    features = build_past_weather_features(
        frame, "kolkata_reference", datetime(2026, 12, 4, 12, tzinfo=timezone.utc),
    )
    assert features["weather_days_previous_7_days"] == 2
    assert features["rainfall_sum_previous_7_days_mm"] == 5.0


def test_weather_price_experiment_requires_explicit_mapping_and_keeps_exact_market_labels():
    prices = pd.DataFrame([
        {"Arrival_Date": f"2026-12-{day:02d}", "Commodity": "Potato", "Market": "Market A", "Variety": "Jyoti", "Modal_Price": 100 + day}
        for day in range(1, 13)
    ] + [
        {"Arrival_Date": f"2026-12-{day:02d}", "Commodity": "Potato", "Market": "Market A APMC", "Variety": "Jyoti", "Modal_Price": 999}
        for day in range(1, 13)
    ])
    feature_rows = []
    for day in range(1, 13):
        feature_rows.append({
            "issue_timestamp_utc": f"2026-12-{day:02d}T12:00:00+00:00", "location_id": "kolkata_reference",
            "rainfall_sum_previous_7_days_mm": float(day), "rainfall_sum_previous_30_days_mm": float(day * 2),
            "temperature_mean_previous_7_days_c": float(day + 20),
            "relative_humidity_mean_previous_7_days_percent": float(day + 50),
            "wind_speed_mean_previous_7_days_m_s": float(day / 2),
        })
    features = pd.DataFrame(feature_rows)
    mapping = pd.DataFrame([{
        "Commodity": "Potato", "Market": "Market A", "Variety": "Jyoti", "location_id": "kolkata_reference",
    }])
    result = analyze_weather_price_correlations(prices, features, mapping, minimum_pairs=10)
    assert not result.empty
    assert set(result["Market"]) == {"Market A"}
    assert (result["paired_observations"] == 12).all()
    assert result["interpretation"].str.contains("not causal").all()
