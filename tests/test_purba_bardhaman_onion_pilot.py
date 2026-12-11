import json
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from ml_engine.agriculture.purba_bardhaman_onion_pilot import (
    collect_purba_bardhaman_onion,
    generate_reports,
    publish_purba_bardhaman_records,
)


def record(day, market="Sheoraphuly APMC", variety="Nasik", modal=3000, minimum=None, maximum=None):
    try:
        numeric_modal = float(modal)
    except (TypeError, ValueError):
        numeric_modal = None
    return {
        "Arrival_Date": day, "Commodity": "Onion", "Commodity_Code": "23",
        "District": "Purba Bardhaman", "Grade": "FAQ", "Market": market,
        "Max_Price": str(maximum if maximum is not None else numeric_modal + 100 if numeric_modal is not None else modal),
        "Min_Price": str(minimum if minimum is not None else numeric_modal - 100 if numeric_modal is not None else modal),
        "Modal_Price": str(modal), "State": "West Bengal", "Variety": variety,
    }


class FakeClient:
    config = type("Config", (), {"resource_id": "research-resource"})()

    def __init__(self, pages, fail_at=None):
        self.pages = list(pages)
        self.fail_at = fail_at
        self.calls = []

    def fetch_page(self, offset, limit, filters):
        self.calls.append((offset, limit, filters.copy()))
        if self.fail_at == offset:
            raise RuntimeError("source unavailable")
        return self.pages.pop(0)


def test_exact_duplicates_conflicts_and_exact_labels_are_preserved(tmp_path):
    rows = [
        record("01/01/2024"), record("01/01/2024"),
        record("01/01/2024", modal=3200),
        record("02/01/2024", market="Sheoraphuly", variety="Nasik"),
        record("02/01/2024", market="Sheoraphuly APMC", variety="Dry F.A.Q."),
    ]
    result = publish_purba_bardhaman_records(rows, output_dir=tmp_path)
    assert result["records_retrieved"] == 5
    assert result["unique_observations_after_exact_deduplication"] == 4
    assert result["exact_duplicate_extra_rows"] == 1
    assert result["conflicting_observation_keys"] == 1
    assert result["conflicting_observation_variants"] == 2
    observations = pd.read_csv(tmp_path / "historical_observations.csv")
    assert len(observations) == 4
    conflicts = pd.read_csv(tmp_path / "conflicting_observations.csv")
    assert set(conflicts.Modal_Price.astype(int)) == {3000, 3200}
    assert set(zip(observations.Market, observations.Variety)) == {
        ("Sheoraphuly APMC", "Nasik"), ("Sheoraphuly", "Nasik"),
        ("Sheoraphuly APMC", "Dry F.A.Q."),
    }


def test_price_order_date_coverage_and_missing_intervals_are_reported(tmp_path):
    rows = [record("01/01/2024"), record("04/01/2024"), record("07/01/2024", minimum=3500),
            record("not-a-date", modal="NaN"), record("08/01/2024", modal=-1),
            record("09/01/2024", modal="inf")]
    publish_purba_bardhaman_records(rows, output_dir=tmp_path)
    summary = generate_reports(tmp_path, {"records_retrieved": len(rows), "retrieval_date_utc": "2026-01-01"})
    quality = json.loads((tmp_path / "data_quality_report.json").read_text())
    coverage = pd.read_csv(tmp_path / "coverage_summary.csv").iloc[0]
    gaps = pd.read_csv(tmp_path / "missing_observation_intervals.csv")
    assert summary["date_coverage"] == {"first": "2024-01-01", "latest": "2024-01-09"}
    assert quality["rows_with_invalid_price_ordering"] == 1
    assert quality["invalid_or_missing_dates"] == 1
    assert quality["rows_with_nonpositive_modal_prices"] == 1
    assert quality["non_finite_numeric_price_values_by_field"]["Modal_Price"] == 1
    assert coverage.missing_calendar_days_between_observations == 4
    assert list(gaps.missing_calendar_dates) == [2, 2]
    production = pd.read_csv(tmp_path / "production_context.csv")
    assert set(production.reporting_year if "reporting_year" in production else production.estimate_year) == {"2021-22", "2022-23"}
    assert production.derived_yield_kg_per_hectare.notna().all()
    assert production.yield_as_reported.isna().all()
    assert production.yield_derivation_status.str.contains("not a source-reported yield").all()
    assert coverage.days_since_latest_as_of_run >= 0
    assert (tmp_path / "market_coverage.csv").exists()
    assert (tmp_path / "variety_coverage.csv").exists()
    assert (tmp_path / "series_qualification_report.csv").exists()


def test_qualification_screens_are_separate_and_screen_not_model_claim(tmp_path):
    rows = []
    dates = pd.date_range("2022-01-01", periods=700, freq="D")
    for i, day in enumerate(dates):
        rows.append(record(day.strftime("%d/%m/%Y"), modal=3000 + i % 5))
    # An unresolved key remains present in the raw audit but cannot become a target row.
    rows.extend([record(dates[100].strftime("%d/%m/%Y"), modal=3500),
                 record(dates[4].strftime("%d/%m/%Y"), market="Sheoraphuly", modal=2900)])
    publish_purba_bardhaman_records(rows, output_dir=tmp_path)
    summary = generate_reports(tmp_path, {"records_retrieved": len(rows), "retrieval_date_utc": "2026-01-01"})
    assert summary["qualification_counts"]["exact_series_reviewed"] == 2
    assert summary["eligibility_is_screening_not_proven_performance"] is True
    assert summary["district_comparison"][-1]["district"] == "Purba Bardhaman"
    assert summary["freshness_review"]["freshness_threshold_days"] == 30
    qualification = json.loads((tmp_path / "market_series_qualification_summary.json").read_text())
    qualified = next(row for row in qualification["series"]["descriptive"] if row["market_exact"] == "Sheoraphuly APMC")
    assert qualified["descriptive_ready"] is True
    one_day = next(row for row in qualification["series"]["one_day"] if row["market_exact"] == "Sheoraphuly APMC")
    seven_day = next(row for row in qualification["series"]["seven_day"] if row["market_exact"] == "Sheoraphuly APMC")
    assert one_day["predictive_experiment_eligible"] is True
    assert seven_day["predictive_experiment_eligible"] is True
    assert one_day["weather_based_experiment_eligible"] is False
    assert qualification["weather_or_arrivals_used"] is False


def test_paginated_acquisition_retains_snapshots_provenance_and_no_credentials(tmp_path):
    rows = [record("01/01/2024"), record("02/01/2024")]
    client = FakeClient([
        {"total": 2, "records": rows[:1]}, {"total": 2, "records": rows[1:]},
    ])
    manifest = collect_purba_bardhaman_onion(
        client=client, output_dir=tmp_path, page_size=1, page_delay_seconds=0,
    )
    assert [call[0] for call in client.calls] == [0, 1]
    assert client.calls[0][2] == {"state": "West Bengal", "district": "Purba Bardhaman", "commodity": "Onion"}
    assert manifest["records_retrieved"] == manifest["reported_total_records"] == 2
    assert [page["source_reported_total"] for page in manifest["pages"]] == [2, 2]
    assert len(manifest["pages"]) == 2
    assert len(list((tmp_path / "raw").rglob("page_*.json"))) == 2
    contents = (tmp_path / "collection_manifest.json").read_text()
    assert "api-key" not in contents.casefold()
    assert manifest["credential_stored"] is False
    repro = json.loads((tmp_path / "reproducibility_manifest.json").read_text())
    assert "historical_observations.csv" in repro["files_sha256"]
    assert repro["secrets_included"] is False
    production_source = Path("research/west_bengal/district_crop_production.csv")
    assert repro["source_input_sha256"][str(production_source)] == hashlib.sha256(production_source.read_bytes()).hexdigest()
    source_hash = hashlib.sha256((tmp_path / "historical_observations.csv").read_bytes()).hexdigest()
    assert repro["files_sha256"]["historical_observations.csv"] == source_hash
    for page in manifest["pages"]:
        snapshot_hash = hashlib.sha256((tmp_path / page["snapshot_path"]).read_bytes()).hexdigest()
        assert snapshot_hash == page["snapshot_sha256"]


def test_failed_collection_does_not_publish_completion_manifest(tmp_path):
    client = FakeClient([{"total": 2, "records": [record("01/01/2024")]}], fail_at=1)
    with pytest.raises(RuntimeError, match="source unavailable"):
        collect_purba_bardhaman_onion(client=client, output_dir=tmp_path, page_size=1, page_delay_seconds=0)
    assert not (tmp_path / "collection_manifest.json").exists()
    assert len(list((tmp_path / "raw").rglob("page_*.json"))) == 1


def test_pagination_rejects_a_changing_source_total(tmp_path):
    client = FakeClient([
        {"total": 2, "records": [record("01/01/2024")]},
        {"total": 3, "records": [record("02/01/2024")]},
    ])
    with pytest.raises(RuntimeError, match="total changed"):
        collect_purba_bardhaman_onion(client=client, output_dir=tmp_path, page_size=1, page_delay_seconds=0)
    assert not (tmp_path / "collection_manifest.json").exists()
