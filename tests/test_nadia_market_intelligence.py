from datetime import date, timedelta

import pandas as pd

from ml_engine.agriculture.nadia_market_intelligence import (
    eligible_series,
    historical_rankings,
    market_comparisons,
    period_summaries,
    prepare_observations,
    run_analysis,
    summarize_series,
)


SOURCE_FIELDS = [
    "Arrival_Date", "Commodity", "Commodity_Code", "District", "Grade",
    "Market", "Max_Price", "Min_Price", "Modal_Price", "State", "Variety",
]


def source_rows(series, *, start=date(2024, 1, 1), step=10):
    rows = []
    for market, variety, prices in series:
        for index, price in enumerate(prices):
            day = start + timedelta(days=index * step)
            rows.append({
                "Arrival_Date": day.strftime("%d/%m/%Y"), "Commodity": "Onion",
                "Commodity_Code": "23", "District": "Nadia", "Grade": "FAQ",
                "Market": market, "Max_Price": str(price + 5), "Min_Price": str(price - 5),
                "Modal_Price": str(price), "State": "West Bengal", "Variety": variety,
                "arrival_date_iso": day.isoformat(), "Min_Price_numeric": str(price - 5),
                "Modal_Price_numeric": str(price), "Max_Price_numeric": str(price + 5),
            })
    return pd.DataFrame(rows)


def readiness_rows(series):
    return pd.DataFrame([
        {"market_exact": market, "variety_exact": variety, "descriptive_ready": True,
         "classification": "suitable_for_historical_visualization",
         "valid_conflict_free_observations": len(prices)}
        for market, variety, prices in series
    ])


def test_series_selection_and_conflict_exclusion_use_exact_market_and_variety():
    series = [
        ("Market", "FAQ", [100, 110, 120]),
        ("Market APMC", "FAQ", [200, 210, 220]),
        ("Market", "Nasik", [300, 310]),
        ("Unqualified", "FAQ", [400]),
    ]
    readiness = readiness_rows(series[:3])
    readiness.loc[(readiness.market_exact == "Market") & (readiness.variety_exact == "FAQ"), "valid_conflict_free_observations"] = 2
    assert eligible_series(readiness) == {("Market", "FAQ"), ("Market APMC", "FAQ"), ("Market", "Nasik")}
    source = source_rows(series)
    # Two distinct source variants at one exact key are both excluded.
    conflict = source.iloc[0].copy()
    conflict["Grade"] = "Non-FAQ"
    conflict["Modal_Price"] = "105"
    conflict["Modal_Price_numeric"] = "105"
    conflict["Min_Price"] = "100"
    conflict["Min_Price_numeric"] = "100"
    conflict["Max_Price"] = "110"
    conflict["Max_Price_numeric"] = "110"
    source = pd.concat([source, pd.DataFrame([conflict])], ignore_index=True)
    conflicts = pd.DataFrame(columns=["arrival_date", "market_exact", "variety_exact"])
    clean, audit = prepare_observations(source, readiness, conflicts)
    assert set(zip(clean.market_exact, clean.variety_exact)) == {
        ("Market", "FAQ"), ("Market APMC", "FAQ"), ("Market", "Nasik")
    }
    assert clean.loc[(clean.market_exact == "Market") & (clean.variety_exact == "FAQ")].shape[0] == 2
    assert audit["conflicted_rows_excluded_from_selected_series"] == 2
    assert audit["selected_series_count"] == 3


def test_historical_statistics_and_changes_are_between_observations():
    series = [("Market", "FAQ", [100, 110, 105])]
    clean, _ = prepare_observations(
        source_rows(series, step=1), readiness_rows(series),
        pd.DataFrame(columns=["arrival_date", "market_exact", "variety_exact"]),
    )
    # Create irregular gaps without filling missing calendar dates.
    clean.loc[clean.index[1], "_date"] = pd.Timestamp("2024-01-04")
    clean.loc[clean.index[2], "_date"] = pd.Timestamp("2024-01-10")
    stats, gaps, repeated = summarize_series(clean)
    summary, changes, volatility, coverage = stats
    row = summary.iloc[0]
    assert row.observations == 3
    assert row.average_modal_price_inr_per_quintal == 105
    assert row.median_modal_price_inr_per_quintal == 105
    assert row.price_mad_inr_per_quintal == 5
    assert list(changes.calendar_days_elapsed) == [3, 6]
    assert list(changes.change_inr_per_quintal_between_observations) == [10, -5]
    assert list(coverage.missing_calendar_dates_inside_span) == [7]
    assert len(gaps) == 2
    assert "not a calendar-day change" in changes.iloc[0].change_semantics


def test_market_comparison_matches_exact_dates_and_ranks_only_common_periods():
    series = [
        ("Market", "FAQ", [100 + i for i in range(12)]),
        ("Market APMC", "FAQ", [110 + i for i in range(12)]),
    ]
    clean, _ = prepare_observations(
        source_rows(series, step=10), readiness_rows(series),
        pd.DataFrame(columns=["arrival_date", "market_exact", "variety_exact"]),
    )
    comparisons, matched_dates = market_comparisons(clean)
    result = comparisons.iloc[0]
    assert result.matched_dates == 12
    assert result.matched_span_calendar_days == 111
    assert result.median_price_a_minus_b_inr_per_quintal == -10
    assert result.comparison_eligible_for_descriptive_ranking
    assert len(matched_dates) == 12
    rankings = historical_rankings(clean).set_index("market_exact")
    assert rankings.loc["Market", "ranking_eligible"]
    assert rankings.loc["Market", "rank_lowest_median_price"] == 1
    assert rankings.loc["Market APMC", "rank_highest_median_price"] == 1


def test_short_comparison_windows_are_reported_but_not_ranked():
    series = [
        ("Market", "FAQ", [100, 110, 120]),
        ("Market APMC", "FAQ", [90, 100, 110]),
    ]
    clean, _ = prepare_observations(
        source_rows(series, step=1), readiness_rows(series),
        pd.DataFrame(columns=["arrival_date", "market_exact", "variety_exact"]),
    )
    comparisons, _ = market_comparisons(clean)
    assert comparisons.iloc[0].matched_dates == 3
    assert not comparisons.iloc[0].comparison_eligible_for_descriptive_ranking
    assert not historical_rankings(clean).ranking_eligible.any()


def test_monthly_and_yearly_summaries_retain_observation_counts():
    series = [("Market", "FAQ", [100, 110, 120])]
    clean, _ = prepare_observations(
        source_rows(series, start=date(2023, 12, 20), step=20), readiness_rows(series),
        pd.DataFrame(columns=["arrival_date", "market_exact", "variety_exact"]),
    )
    monthly, yearly, month_of_year, seasonality = period_summaries(clean)
    assert monthly.observations.sum() == 3
    assert yearly.observations.sum() == 3
    assert month_of_year.observations.sum() == 3
    assert set(yearly.year) == {2023, 2024}
    assert not seasonality.seasonal_pattern_supported.any()


def test_reproducible_report_generation_writes_metadata_and_outputs(tmp_path):
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    series = [
        ("Market", "FAQ", [100 + i for i in range(12)]),
        ("Market APMC", "FAQ", [110 + i for i in range(12)]),
    ]
    source_rows(series, step=10)[SOURCE_FIELDS + [
        "arrival_date_iso", "Min_Price_numeric", "Modal_Price_numeric", "Max_Price_numeric"
    ]].to_csv(pilot / "historical_observations.csv", index=False)
    readiness_rows(series).to_csv(pilot / "descriptive_readiness.csv", index=False)
    pd.DataFrame(columns=["arrival_date", "market_exact", "variety_exact"]).to_csv(
        pilot / "conflicting_observations.csv", index=False
    )
    output = tmp_path / "market_intelligence"
    first = run_analysis(pilot, output, analysis_date="2026-12-11", make_plots=False)
    summary_text = (output / "research_summary.md").read_text()
    second = run_analysis(pilot, output, analysis_date="2026-12-11", make_plots=False)
    assert first["selected_series"] == 2
    assert second["observations_analyzed"] == 24
    assert "historical_observations.csv" in summary_text
    assert (output / "research_summary.json").is_file()
    assert (output / "analysis_manifest.json").is_file()
    report = pd.read_csv(output / "market_comparisons.csv")
    assert report.iloc[0].source_dataset == "historical_observations.csv"
    assert report.iloc[0].analysis_date == "2026-12-11"
    assert report.iloc[0].matched_dates == 12
