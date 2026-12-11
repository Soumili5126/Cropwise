import json
from pathlib import Path

import pandas as pd
import pytest

from ml_engine.agriculture.nadia_supply_weather import normalize_arrivals
from ml_engine.agriculture.nadia_supply_qualification import (
    NORMALIZED_COLUMNS,
    align_market_dates,
    audit_arrival_completeness,
    audit_event_availability,
    normalize_research_schema,
    publish_qualification_bundle,
    validate_normalized_schema,
)


def _source_row(day="2024-01-02", market="Kalyani", quantity=12):
    return {
        "t": day, "state": "West Bengal", "district_name": "Nadia", "market_name": market,
        "market_id": 1, "cmdty": "Onion", "qty": quantity,
    }


def _normalized(rows):
    return normalize_research_schema(normalize_arrivals(rows))


def _price(day="02/01/2024", market="Kalyani", commodity="Onion", variety="Nasik"):
    return {"Arrival_Date": day, "Market": market, "Commodity": commodity, "Variety": variety,
            "Modal_Price": "100", "Min_Price": "90", "Max_Price": "110"}


def test_unit_and_publication_timestamp_remain_unknown_and_block_feature_eligibility():
    frame = _normalized([_source_row()])
    assert list(frame.columns) == NORMALIZED_COLUMNS
    assert pd.isna(frame.iloc[0].arrival_unit)
    assert frame.iloc[0].unit_status.startswith("unit_not_returned")
    assert pd.isna(frame.iloc[0].publication_timestamp_utc)
    assert frame.iloc[0].publication_timestamp_status == "not_returned_by_CEDA_quantity_response"
    assert not frame.iloc[0].arrival_feature_eligible
    validate_normalized_schema(frame)
    with pytest.raises(ValueError, match="cannot establish unit"):
        validate_normalized_schema(frame.assign(arrival_feature_eligible=True))


def test_market_date_completeness_keeps_absent_dates_as_gaps_and_counts_conflicts():
    rows = [_source_row("2024-01-01", quantity=10), _source_row("2024-01-01", quantity=10),
            _source_row("2024-01-01", quantity=11), _source_row("2024-01-03", quantity=12)]
    frame = _normalized(rows)
    coverage, gaps, duplicates = audit_arrival_completeness(frame)
    assert coverage.iloc[0].records == 4
    assert coverage.iloc[0].distinct_observation_dates == 2
    assert coverage.iloc[0].missing_dates_inside_observed_span == 1
    assert gaps.iloc[0].missing_calendar_dates == 1
    assert "not evidence of zero" in gaps.iloc[0].gap_classification
    assert duplicates.iloc[0].records == 3
    assert duplicates.iloc[0].distinct_quantities == 2
    assert duplicates.iloc[0].duplicate_type == "conflicting_quantities"


def test_price_alignment_requires_exact_market_date_and_commodity():
    arrivals = _normalized([_source_row(), _source_row("2024-01-03"), _source_row(market="Kalyani APMC")])
    prices = pd.DataFrame([
        _price(), _price(commodity="Onions"), _price(day="03/01/2024", market="Kalyani APMC"),
    ])
    audit = align_market_dates(arrivals, prices)
    assert audit.iloc[0].alignment_status == "matched_exact_market_date_crop_no_variety_dimension"
    assert audit.iloc[0].matching_price_varieties == 1
    assert audit.iloc[0].variety_assignment == "not_available_and_not_inferred"
    assert audit.iloc[1].alignment_status == "no_exact_market_date_crop_price_match"
    assert audit.iloc[2].alignment_status == "no_exact_market_date_crop_price_match"
    assert not audit.arrival_feature_eligible.any()


def test_missing_quantity_is_invalid_and_never_replaced_with_zero():
    frame = _normalized([_source_row(quantity=None)])
    assert pd.isna(frame.iloc[0].arrival_quantity)
    assert frame.iloc[0].quality_status == "invalid_or_missing_quantity"
    coverage, _, _ = audit_arrival_completeness(frame)
    assert coverage.iloc[0].missing_quantity_records == 1


def test_event_availability_rejects_retrospective_only_records_as_issue_time_features():
    event = pd.DataFrame([{
        "large_movement_20pct": True, "issue_date": "2024-01-10", "target_date": "2024-01-11",
        "market": "Kalyani", "variety": "Nasik", "horizon_days": 1,
    }])
    arrivals = _normalized([_source_row("2024-01-09", quantity=8), _source_row("2024-01-10", quantity=100)])
    result = audit_event_availability(event, arrivals).iloc[0]
    assert result.retrospective_strictly_prior_arrival_exists
    assert result.latest_prior_observation_date == "2024-01-09"
    assert not result.verified_publication_timestamp_exists
    assert not result.usable_as_issue_time_feature
    assert result.availability_classification == "retrospective_only_publication_time_unknown"


def test_qualification_bundle_is_atomic_immutable_and_reproducible(tmp_path):
    pilot = Path("research/west_bengal/pilots/nadia_onion")
    bundle = publish_qualification_bundle(pilot_dir=pilot, output_root=tmp_path / "published")
    assert (bundle / "manifest.json").exists()
    assert (bundle / "normalized_market_arrivals.csv").exists()
    assert (bundle / "market_year_completeness.csv").exists()
    assert (bundle / "price_arrival_alignment.csv").exists()
    manifest_before = (bundle / "manifest.json").read_bytes()
    second = publish_qualification_bundle(pilot_dir=pilot, output_root=tmp_path / "published")
    assert second == bundle
    assert (bundle / "manifest.json").read_bytes() == manifest_before
    manifest = json.loads(manifest_before)
    assert manifest["publication_policy"] == "immutable_content_addressed_atomic_directory_publish"
    summary = json.loads((bundle / "qualification_summary.json").read_text())
    assert summary["source_rows"] == 4810
    assert summary["exact_market_date_crop_price_matches"] == 3474
    assert summary["unit_verified_rows"] == 0
    assert summary["publication_timestamp_verified_rows"] == 0
    assert summary["arrival_feature_eligible"] is False
    assert summary["event_availability"]["verified_available_at_issue_count"] == 0
