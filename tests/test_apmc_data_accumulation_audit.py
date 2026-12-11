from datetime import date, timedelta

import pandas as pd

from ml_engine.evaluation.apmc_data_accumulation_audit import (
    build_accumulation_audit,
    render_report,
)


SERIES = ("potato", "Bara Bazar (Posta Bazar) APMC", "Jyoti")


def _write_series(processed_dir, days=300, omit=()):
    processed_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    start = date(2025, 1, 1)
    for offset in range(days):
        if offset in omit:
            continue
        rows.append({
            "Arrival_Date": start + timedelta(days=offset),
            "Market": SERIES[1],
            "Commodity": "Potato",
            "Variety": SERIES[2],
            "Modal_Price": 100 + offset,
        })
    pd.DataFrame(rows).to_csv(processed_dir / "mandi_prices_potato_cleaned.csv", index=False)


def test_accumulation_audit_counts_exact_targets_gaps_and_embargo(tmp_path):
    processed = tmp_path / "processed"
    _write_series(processed, days=300, omit=(100,))
    audit, summary = build_accumulation_audit(
        processed_dir=processed,
        as_of_date=date(2025, 10, 27),
        freshness_threshold_days=30,
        series_combinations=[SERIES],
    )

    assert len(audit) == 2
    assert audit["Exact_Target_Matches"].tolist() == [297, 291]
    assert audit["Observation_Gaps_Count"].eq(1).all()
    assert audit["Missing_Calendar_Days_Between_Observations"].eq(1).all()
    assert audit["Horizon_Embargo_Valid"].all()
    assert audit["Training_Rows"].gt(0).all()
    assert audit["Freshness_Status"].eq("fresh").all()
    assert summary["series"][0]["Raw_Observations"] == 299
    assert summary["series"][0]["Unique_Observation_Dates"] == 299


def test_freshness_is_separate_from_split_readiness_and_report_keeps_exact_market(tmp_path):
    processed = tmp_path / "processed"
    _write_series(processed, days=40)
    audit, summary = build_accumulation_audit(
        processed_dir=processed,
        as_of_date=date(2025, 2, 9),
        freshness_threshold_days=30,
        series_combinations=[SERIES],
    )
    assert audit["Freshness_Status"].eq("fresh").all()
    assert not audit["All_Split_Minimums_Met"].any()
    report = render_report(audit, summary)
    assert SERIES[1] in report
    assert "Freshness describes recency only" in report
    assert "No models were trained" in report
