from dataclasses import replace

from ml_engine.agriculture.source_qualification import (
    SourceProfile, classify_profile, provenance_sha256, validate_observation,
    validate_profile,
)


def profile(**changes):
    values = SourceProfile(
        source_id="test", name="Test source", official_status="official",
        dataset_coverage="daily observations", geographic_coverage="market",
        crop_coverage="onion", historical_period="2020-2025",
        measurement_unit="tonne", unit_evidence="source field definition",
        variety_availability="not provided", date_semantics="market observation date",
        publication_timestamp="row-level timestamp", access="API",
        update_frequency="daily", licensing="documented", limitations="test",
        source_class="potentially_suitable_for_historical_feature_research",
    )
    return replace(values, **changes)


def test_profile_requires_metadata_and_explicit_unit_for_historical_features():
    assert validate_profile(profile()) == []
    unknown_unit = profile(measurement_unit=None)
    assert "historical feature class requires an explicit measurement unit" in validate_profile(unknown_unit)
    assert classify_profile(unknown_unit) == "not_suitable_with_current_metadata"


def test_forecast_class_requires_archived_issue_time_evidence():
    candidate = profile(source_class="potentially_suitable_for_forecasting_experiments")
    assert any("verified issue-time evidence" in error for error in validate_profile(candidate))
    verified = profile(
        source_class="potentially_suitable_for_forecasting_experiments",
        availability_evidence="verified_archived_issue_time",
    )
    assert validate_profile(verified) == []
    assert classify_profile(verified) == "potentially_suitable_for_forecasting_experiments"


def test_observation_validates_dates_exact_market_units_and_timestamp_timezone():
    row = {
        "observation_date": "2025-01-02", "market": "Karimpur APMC",
        "commodity": "Onion", "unit": "tonne", "published_at": "2025-01-02T15:00:00Z",
    }
    assert validate_observation(row, expected_market="Karimpur APMC", expected_unit="tonne") == []
    errors = validate_observation({**row, "market": "Karimpur", "unit": None, "published_at": "2025-01-02T15:00:00"}, expected_market="Karimpur APMC", expected_unit="tonne")
    assert "market identity does not match the requested exact label" in errors
    assert "unit is missing or does not match the documented unit" in errors
    assert "published_at must include a timezone" in errors


def test_provenance_hash_is_stable_and_order_independent_for_json_objects():
    assert provenance_sha256({"a": 1, "b": 2}) == provenance_sha256({"b": 2, "a": 1})
    assert provenance_sha256(b"source-response") == provenance_sha256("source-response")
