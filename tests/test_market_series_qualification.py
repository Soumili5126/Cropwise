import json
import pandas as pd

from ml_engine.agriculture.market_series_qualification import analyze, generate_reports


def _rows(n=500, *, market="Exact Market", variety="Local"):
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    return pd.DataFrame({"Arrival_Date": dates, "Market": market, "Variety": variety,
                         "Min_Price": 90, "Modal_Price": 100, "Max_Price": 110,
                         "Grade": "FAQ"})


def test_groups_exact_market_and_variety_without_merging_labels():
    frame = pd.concat([_rows(20), _rows(20, market="Exact Market APMC"), _rows(20, variety="Other")])
    reports = analyze(frame)
    assert set(zip(reports["series_level_coverage"].market_exact, reports["series_level_coverage"].variety_exact)) == {
        ("Exact Market", "Local"), ("Exact Market APMC", "Local"), ("Exact Market", "Other")}


def test_detects_duplicate_counts_conflicts_and_preserves_conflict_exclusion():
    frame = pd.concat([_rows(20), _rows(1).assign(Modal_Price=120)])
    dups = pd.DataFrame([{"Market":"Exact Market", "Variety":"Local", "exact_duplicate_count":"3"}])
    report = analyze(frame, dups)
    assert report["conflict_investigation"].iloc[0].price_conflict
    assert report["conflict_investigation"].iloc[0].resolution.startswith("unresolved")
    assert report["duplicate_analysis"].iloc[0].extra_source_rows == 2
    assert report["horizon_1_day_readiness"].iloc[0].valid_conflict_free_source_dates == 19


def test_missing_calendar_gaps_and_descriptive_predictive_classifications():
    frame = _rows(130).drop(index=[40, 41, 42])
    reports = analyze(frame)
    assert reports["series_level_coverage"].iloc[0].missing_calendar_days_between_first_and_latest == 3
    assert reports["missing_date_continuity"].missing_calendar_days.max() == 3
    assert reports["descriptive_readiness"].iloc[0].descriptive_ready
    assert not reports["horizon_7_day_readiness"].iloc[0].predictive_experiment_eligible


def test_exact_horizon_targets_and_embargoed_splits():
    reports = analyze(_rows(500))
    for horizon in (1, 7):
        row = reports[f"horizon_{horizon}_day_readiness"].iloc[0]
        assert row.exact_target_date_matches == 500 - horizon
        assert row.horizon_embargo_valid
        assert row.train_rows_after_embargo >= 30
        assert row.validation_rows_after_embargo >= 30
        assert row.test_rows_after_embargo >= 30


def test_descriptive_readiness_does_not_require_weather_or_predictive_eligibility():
    reports = analyze(_rows(130))
    assert reports["descriptive_readiness"].iloc[0].descriptive_ready
    assert not reports["horizon_1_day_readiness"].iloc[0].weather_based_experiment_eligible


def test_weather_mapping_report_preserves_provenance_and_unmapped_status(tmp_path):
    rows = _rows(20)
    rows.to_csv(tmp_path / "historical_observations.csv", index=False)
    pd.DataFrame(columns=["Market", "Variety", "exact_duplicate_count"]).to_csv(tmp_path / "exact_duplicate_records.csv", index=False)
    generate_reports(tmp_path)
    weather = json.loads((tmp_path / "weather_mapping_investigation.json").read_text())
    assert weather["status"] == "unmapped"
    assert weather["boundary_source"]["url"].startswith("https://")
    assert weather["coordinates"] is None
    assert weather["production_location_separate_from_market"]
