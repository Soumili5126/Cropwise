from datetime import date, timedelta
import json

import pandas as pd

from ml_engine.evaluation.market_continuity_investigation import build_market_continuity_investigation


def _observation(day, market, variety="Other", commodity="Potato", price=100):
    return {
        "Arrival_Date": day, "Market": market, "Commodity": commodity, "Variety": variety,
        "Min_Price": price - 5, "Modal_Price": price, "Max_Price": price + 5,
        "Grade": "FAQ",
    }


def test_investigation_distinguishes_label_hypothesis_source_gap_and_preprocessing_issue(tmp_path):
    raw_dir, processed_dir = tmp_path / "raw", tmp_path / "processed"
    raw_dir.mkdir()
    processed_dir.mkdir()
    regular = "Bara Bazar (Posta Bazar)"
    apmc = f"{regular} APMC"
    clean_potato = pd.DataFrame([
        {**_observation(date(2025, 11, 1), regular, price=100), "Source_Record_Count": 1},
        {**_observation(date(2025, 11, 3), regular, price=110), "Source_Record_Count": 1},
        {**_observation(date(2025, 11, 1), apmc, price=100), "Source_Record_Count": 1},
        {**_observation(date(2025, 11, 3), apmc, price=110), "Source_Record_Count": 1},
        {**_observation(date(2025, 11, 2), "Isolated Market", price=200), "Source_Record_Count": 1},
        {**_observation(date(2025, 11, 2), "Pipeline Market", price=300), "Source_Record_Count": 1},
    ]).drop(columns="Grade")
    clean_potato.to_csv(processed_dir / "mandi_prices_potato_cleaned.csv", index=False)
    pd.DataFrame(columns=["Arrival_Date", "Market", "Commodity", "Variety", "Min_Price", "Modal_Price", "Max_Price", "Grade", "Source_Record_Count"]).to_csv(processed_dir / "mandi_prices_onion_cleaned.csv", index=False)
    pd.DataFrame(columns=["Arrival_Date", "Market", "Commodity", "Variety", "Min_Price", "Modal_Price", "Max_Price", "Grade", "Source_Record_Count"]).to_csv(processed_dir / "mandi_prices_tomato_cleaned.csv", index=False)

    old_raw = [
        _observation(date(2025, 11, 1), regular, price=100),
        _observation(date(2025, 11, 3), regular, price=110),
        _observation(date(2025, 11, 1), apmc, price=100),
        _observation(date(2025, 11, 3), apmc, price=110),
        _observation(date(2025, 11, 2), "Isolated Market", price=200),
        _observation(date(2025, 11, 2), "Pipeline Market", price=300),
        _observation(date(2025, 11, 10), "Pipeline Market", price=310),
    ]
    pd.DataFrame(old_raw).to_csv(raw_dir / "mandi_prices_potato_archive.csv", index=False)
    recent = [
        _observation(date(2025, 12, 20), "Recent market"),
        _observation(date(2025, 12, 31), "Recent market"),
    ]
    pd.DataFrame(recent).to_csv(raw_dir / "mandi_prices_potato_recent.csv", index=False)
    for crop in ("onion", "tomato"):
        pd.DataFrame(columns=old_raw[0].keys()).to_csv(raw_dir / f"mandi_prices_{crop}_archive.csv", index=False)
    monitoring = pd.DataFrame([
        {"Crop": "potato", "Market": market, "Variety": "Other", "Freshness_Status": "stale"}
        for market in (regular, apmc, "Isolated Market", "Pipeline Market")
    ])
    monitoring_path = tmp_path / "data_refresh_monitoring_report.csv"
    monitoring.to_csv(monitoring_path, index=False)
    (processed_dir / "refresh_history.jsonl").write_text(json.dumps({
        "started_at": "2025-12-01T00:00:00+00:00", "status": "failed",
        "days": 1, "dry_run": True, "errors": ["API request failed after retries."],
    }) + "\n", encoding="utf-8")

    result, summary = build_market_continuity_investigation(
        raw_dir=raw_dir, processed_dir=processed_dir,
        as_of_date=date(2026, 1, 1), freshness_threshold_days=30,
        monitoring_report_path=monitoring_path,
    )
    classifications = result.set_index("Market")["Classification"].to_dict()
    assert classifications[regular] == "Possible market-label transition"
    assert classifications["Isolated Market"] == "Confirmed source reporting gap"
    assert classifications["Pipeline Market"] == "Possible preprocessing issue"
    label_row = result.loc[result.Market.eq(regular)].iloc[0]
    assert label_row.Same_Date_Overlap_Count == 2
    assert label_row.Same_Date_Identical_Modal_Price_Count == 2
    assert apmc in set(result["APMC_Comparison_Market"].dropna())
    assert label_row.Observations_Last_60_Days == 1
    assert label_row.Observations_Last_90_Days == 2
    assert "APMC" in label_row.Alternative_Exact_Market_Labels
    assert label_row.Recommendation
    assert "requests.Timeout or requests.ConnectionError" in summary["failed_refresh_evidence"]
