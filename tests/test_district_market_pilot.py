import json

import pandas as pd
import pytest

from ml_engine.agriculture.district_market_pilot import (
    assess_readiness, collect_pilot, publish_pilot_records, write_agricultural_blocks,
    write_production_validation,
)


def row(date, market="Nadia APMC", variety="Nasik", modal=3000):
    return {"State": "West Bengal", "District": "Nadia", "Market": market,
            "Commodity": "Onion", "Variety": variety, "Arrival_Date": date,
            "Min_Price": str(modal - 100), "Modal_Price": str(modal), "Max_Price": str(modal + 100)}


class FakeClient:
    config = type("Config", (), {"resource_id": "resource-test"})()

    def __init__(self, pages=None, fail=False):
        self.pages, self.fail, self.calls = pages or [], fail, []

    def fetch_page(self, offset, limit, filters):
        self.calls.append((offset, limit, filters.copy()))
        if self.fail:
            raise RuntimeError("source unavailable")
        return self.pages.pop(0)


def test_api_pagination_preserves_pages_and_publishes_only_research_data(tmp_path):
    records = [row("01/01/2024"), row("02/01/2024")]
    client = FakeClient([
        {"total": 2, "records": records[:1]}, {"total": 2, "records": records[1:]},
    ])
    manifest = collect_pilot(client=client, output_dir=tmp_path / "research" / "pilots" / "nadia_onion", page_size=1)
    assert [call[0] for call in client.calls] == [0, 1]
    assert manifest["collected_records"] == 2
    assert len(list((tmp_path / "research" / "pilots" / "nadia_onion" / "raw" / "pages").glob("*.json"))) == 2
    assert not (tmp_path / "datasets").exists()
    assert len(pd.read_csv(tmp_path / "research/pilots/nadia_onion/historical_observations.csv")) == 2
    manifest_text = (tmp_path / "research/pilots/nadia_onion/collection_manifest.json").read_text()
    assert "api-key" not in manifest_text.casefold()
    assert "resource-test" in manifest_text


def test_exact_duplicates_are_deduped_conflicts_retained_and_series_separated(tmp_path):
    rows = [row("01/01/2024"), row("01/01/2024"), row("01/01/2024", modal=3200),
            row("03/01/2024", market="Nadia", variety="Nasik"),
            row("02/01/2024", variety="Local")]
    result = publish_pilot_records(rows, output_dir=tmp_path)
    assert result["unique_records"] == 4
    assert result["exact_duplicate_rows"] == 1
    assert result["conflicting_observation_rows"] == 2
    audit = pd.read_csv(tmp_path / "exact_series_audit.csv")
    assert set(zip(audit.market_exact, audit.variety_exact)) == {("Nadia APMC", "Nasik"), ("Nadia", "Nasik"), ("Nadia APMC", "Local")}
    first = audit[(audit.market_exact == "Nadia APMC") & (audit.variety_exact == "Nasik")].iloc[0]
    assert first.distinct_observation_dates == 1
    assert first.conflicting_observation_keys == 1
    conflicts = pd.read_csv(tmp_path / "conflicting_observations.csv")
    assert set(conflicts.Modal_Price.astype(int)) == {3000, 3200}


def test_date_gaps_and_price_order_are_audited(tmp_path):
    bad = row("01/01/2024", modal=3000)
    bad["Min_Price"] = "3500"
    publish_pilot_records([row("01/01/2024"), row("04/01/2024"), bad], output_dir=tmp_path)
    audit = pd.read_csv(tmp_path / "exact_series_audit.csv")
    series = audit[(audit.market_exact == "Nadia APMC") & (audit.variety_exact == "Nasik")].iloc[0]
    assert series.missing_intervals_days == 2
    assert not bool(series.min_modal_max_consistent)


def test_failed_collection_does_not_publish_a_completed_dataset(tmp_path):
    class PartialClient(FakeClient):
        def fetch_page(self, offset, limit, filters):
            if offset == 0:
                return {"total": 2, "records": [row("01/01/2024")]}
            raise RuntimeError("source unavailable")

    with pytest.raises(RuntimeError, match="source unavailable"):
        collect_pilot(client=PartialClient(), output_dir=tmp_path / "research" / "pilot")
    assert not (tmp_path / "research/pilot/collection_manifest.json").exists()
    assert (tmp_path / "research/pilot/raw/pages/page_00000000.json").exists()
    assert not (tmp_path / "datasets").exists()


def test_readiness_never_uses_volume_alone_for_model_eligibility():
    series = [{"unique_observation_count": 50000, "history_span_days": 2000, "min_modal_max_consistent": True,
               "observed_week_coverage_ratio": 0.75, "conflicting_observation_keys": 0}]
    result = assess_readiness(series, production_available=True, weather_mapped=False)
    assert result["status"] == "data_validated"
    assert result["eligible_for_model_experimentation"] is False
    assert result["observation_volume_alone_confers_readiness"] is False


def test_production_validation_preserves_sources_units_and_blank_yield(tmp_path):
    frame = write_production_validation(output_dir=tmp_path)
    assert set(frame.reporting_year) == {"2021-22", "2022-23"}
    assert set(frame.area_unit_original) == {"thousand hectares"}
    assert set(frame.production_unit_original) == {"thousand tonnes"}
    assert frame["yield"].eq("").all()
    assert frame.verification_status.eq("verified_against_official_pdf_table_and_page").all()


def test_production_blocks_are_not_given_fabricated_weather_coordinates(tmp_path):
    frame = write_agricultural_blocks(output_dir=tmp_path)
    assert set(frame.block_name_as_reported) == {"Karimpur-I", "Chapra", "Krishnaganj", "Nakashipara", "Krishnagar-I"}
    assert frame.latitude.eq("").all()
    assert frame.longitude.eq("").all()
    assert frame.weather_reference_status.eq("unmapped_no_verified_block_centroid_or_field_location").all()
