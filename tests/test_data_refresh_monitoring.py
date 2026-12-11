from datetime import date, timedelta
import json

import pandas as pd

from ml_engine.evaluation.data_refresh_monitoring import (
    build_market_freshness,
    read_refresh_history,
    render_monitoring_report,
    run_report,
)


def _write_rows(path, commodity="Potato", market="Market A", variety="Jyoti", count=35, start=date(2026, 10, 1)):
    rows = [{
        "Arrival_Date": start + timedelta(days=index), "Commodity": commodity,
        "Market": market, "Variety": variety, "Modal_Price": 100 + index,
    } for index in range(count)]
    pd.DataFrame(rows).to_csv(path, index=False)


def test_market_freshness_keeps_apmc_separate_and_marks_missing_and_stale(tmp_path):
    path = tmp_path / "mandi_prices_potato_cleaned.csv"
    rows = []
    for market, count in (("Market A", 35), ("Market A APMC", 3)):
        rows.extend({
            "Arrival_Date": date(2026, 10, 1) + timedelta(days=index), "Commodity": "Potato",
            "Market": market, "Variety": "Jyoti", "Modal_Price": 100 + index,
        } for index in range(count))
    pd.DataFrame(rows).to_csv(path, index=False)
    expected = (
        ("potato", "Market A", "Jyoti"),
        ("potato", "Market A APMC", "Jyoti"),
        ("potato", "Missing Market", "Jyoti"),
    )
    frame, summary = build_market_freshness(
        tmp_path, as_of_date=date(2026, 11, 20), freshness_threshold_days=30,
        expected_series=expected,
    )
    regular = frame.loc[frame.Market.eq("Market A")].iloc[0]
    apmc = frame.loc[frame.Market.eq("Market A APMC")].iloc[0]
    missing = frame.loc[frame.Market.eq("Missing Market")].iloc[0]
    assert regular.Total_Observations == 35
    assert regular.Data_Status == "fresh"
    assert apmc.Data_Status == "insufficient_history"
    assert apmc.Freshness_Status == "stale"
    assert missing.Data_Status == "missing"
    assert summary["crops"]["potato"]["missing_series"] >= 1


def test_history_redacts_secrets_and_report_includes_failed_attempt(tmp_path):
    history = tmp_path / "refresh_history.jsonl"
    history.write_text(json.dumps({
        "started_at": "2026-11-20T00:00:00+00:00", "status": "failed",
        "api_collection_status": "success",
        "feature_generation": {"status": "success", "crops_generated": 2},
        "training_dataset_preparation": {
            "status": "failed", "csvs_regenerated": 0, "target_rows_added": 0,
            "validation_failures": 1,
            "failed_crop_horizons": [{"combination": "tomato_7_day", "error": "bad input in /tmp/private.csv"}],
        },
        "errors": ["API request ?api-key=topsecret failed at /home/internal/refresh.py"],
        "files_updated": ["/private/path.csv"],
    }) + "\n", encoding="utf-8")
    records, malformed = read_refresh_history(history)
    assert malformed == 0
    assert "topsecret" not in json.dumps(records)
    assert "/private/path.csv" not in json.dumps(records)
    minimal = {
        "coverage": {"as_of_date": "2026-11-20", "freshness_threshold_days": 30,
                     "insufficient_history_observations": 30, "crops": {}},
        "latest_refresh": records[0], "last_successful_refresh": None,
        "recent_refreshes": records,
        "freshness": pd.DataFrame(),
        "refresh_counts": {"total": 1, "success": 0, "partial_success": 0, "failure": 1,
                           "malformed_history_lines": 0},
        "warnings": [],
    }
    report = render_monitoring_report(minimal)
    assert "FAILED REFRESH ATTEMPTS" in report
    assert "topsecret" not in report
    assert "api=success" in report
    assert "training=failed" in report
    assert "failed_crop_horizons=tomato_7_day" in report
    assert "/tmp/private.csv" not in json.dumps(records)
    assert "/home/internal" not in report


def test_run_report_writes_csv_and_text_without_refreshing_data(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    _write_rows(processed / "mandi_prices_potato_cleaned.csv", count=2)
    clean_path = processed / "mandi_prices_potato_cleaned.csv"
    before = clean_path.read_bytes()
    csv_path = tmp_path / "reports/report.csv"
    text_path = tmp_path / "reports/report.txt"
    frame, _ = run_report(processed, csv_path, text_path)
    assert csv_path.is_file() and text_path.is_file()
    assert frame.loc[frame.Market.eq("Market A"), "Total_Observations"].iloc[0] == 2
    assert clean_path.read_bytes() == before
