import json
import hashlib

import pandas as pd

from ml_engine.agriculture.nadia_hooghly_benchmark import (
    COMMON_CUTOFF,
    MIN_TEST_PAIRS,
    _exact_pairs,
    _prepare_district,
    assess_common_eligibility,
    build_common_windows,
    check_hash,
    embargo_safe_training_pairs,
    run_benchmark,
    sha256_file,
)


FIELDS = [
    "Arrival_Date", "Commodity", "Commodity_Code", "District", "Grade", "Market",
    "Max_Price", "Min_Price", "Modal_Price", "State", "Variety",
]


def make_source(days=240, start="2023-01-01"):
    rows = []
    for district, offset in (("Nadia", 0), ("Hooghly", 500)):
        for i, day in enumerate(pd.date_range(start, periods=days, freq="D")):
            price = 1000 + offset + i * 2 + i % 5
            rows.append({
                "Arrival_Date": day.strftime("%d/%m/%Y"), "Commodity": "Onion", "Commodity_Code": "23",
                "District": district, "Grade": "FAQ", "Market": "Exact Market",
                "Max_Price": str(price + 100), "Min_Price": str(price - 100), "Modal_Price": str(price),
                "State": "West Bengal", "Variety": "Nasik",
            })
    return pd.DataFrame(rows, columns=FIELDS)


def test_exact_district_market_variety_grouping_and_conflict_exclusion():
    source = make_source(40)
    conflict_variant = source.loc[
        source.District.eq("Nadia") & pd.to_datetime(source.Arrival_Date, dayfirst=True).eq(pd.Timestamp("2023-01-11"))
    ].iloc[0].copy()
    conflict_variant["Grade"] = "Non-FAQ"
    conflict_variant["Modal_Price"] = "9999"
    conflict_variant["Max_Price"] = "10099"
    source = pd.concat([source, pd.DataFrame([conflict_variant])], ignore_index=True)
    conflicts = pd.DataFrame([{
        "arrival_date": "12/01/2023", "market_exact": "Exact Market", "variety_exact": "Nasik",
    }])
    empty_read = pd.DataFrame()
    nadia = _prepare_district(source, conflicts, "Nadia", pd.Timestamp("2023-02-15"))
    hooghly = _prepare_district(source, empty_read, "Hooghly", pd.Timestamp("2023-02-15"))
    assert set(nadia.District) == {"Nadia"}
    assert set(hooghly.District) == {"Hooghly"}
    assert nadia.Market.unique().tolist() == hooghly.Market.unique().tolist() == ["Exact Market"]
    assert not nadia.Arrival_Date.isin(pd.to_datetime(["2023-01-11", "2023-01-12"])).any()
    assert len(hooghly) == 40


def test_target_date_matching_does_not_fill_missing_dates():
    source = make_source(12)
    day_two = pd.Timestamp("2023-01-02")
    source = source.loc[~pd.to_datetime(source.Arrival_Date, dayfirst=True).eq(day_two)]
    clean = _prepare_district(source, pd.DataFrame(), "Nadia", pd.Timestamp("2023-12-31"))
    series = clean.loc[clean.District.eq("Nadia")]
    pairs = _exact_pairs(series, 1)
    assert pd.Timestamp("2023-01-01") not in set(pairs.Arrival_Date)
    assert pd.Timestamp("2023-01-03") in set(pairs.Arrival_Date)
    assert not pairs.target_date.eq(day_two).any()


def test_common_selection_criteria_and_window_freshness():
    source = make_source(240)
    clean = _prepare_district(source, pd.DataFrame(), "Nadia", pd.Timestamp("2023-08-28"))
    series = clean.loc[clean.District.eq("Nadia")]
    pairs = _exact_pairs(series, 7)
    windows = build_common_windows("2023-08-28", window_days=30, count=2)
    result = assess_common_eligibility(series, pairs, 7, windows, pd.Timestamp("2023-08-28"))
    assert result["selected"]
    assert result["minimum_training_pairs"] >= 50
    assert result["minimum_test_pairs"] >= MIN_TEST_PAIRS
    assert len(result["window_pairs"]) == 2


def test_horizon_embargo_and_training_median_ignore_future_rows():
    source = make_source(240)
    clean = _prepare_district(source, pd.DataFrame(), "Nadia", pd.Timestamp("2023-12-31"))
    series = clean.loc[clean.District.eq("Nadia")]
    pairs = _exact_pairs(series, 7)
    evaluation_origin = pd.Timestamp("2023-06-15")
    train = embargo_safe_training_pairs(pairs, evaluation_origin, 7)
    assert (train.target_date < evaluation_origin - pd.Timedelta(7, unit="D")).all()
    median = train.origin_price.median()

    future_source = source.copy()
    dates = pd.to_datetime(future_source.Arrival_Date, dayfirst=True)
    future = future_source.District.eq("Nadia") & dates.ge(evaluation_origin)
    future_source.loc[future, "Modal_Price"] = "99999"
    future_source.loc[future, "Min_Price"] = "99899"
    future_source.loc[future, "Max_Price"] = "100099"
    changed = _prepare_district(future_source, pd.DataFrame(), "Nadia", pd.Timestamp("2023-12-31"))
    changed_pairs = _exact_pairs(changed.loc[changed.District.eq("Nadia")], 7)
    changed_train = embargo_safe_training_pairs(changed_pairs, evaluation_origin, 7)
    assert changed_train.origin_price.median() == median
    assert changed_train.Arrival_Date.max() < evaluation_origin


def test_hash_validation_detects_mismatch(tmp_path):
    path = tmp_path / "immutable.csv"
    path.write_text("source\n", encoding="utf-8")
    expected = sha256_file(path)
    assert check_hash(path, expected)
    assert not check_hash(path, "0" * 64)


def test_full_benchmark_provenance_aggregation_and_reproducibility(tmp_path):
    output = tmp_path / "benchmark"
    summary = run_benchmark(output_dir=output)
    manifest_a = json.loads((output / "reproducibility_manifest.json").read_text())
    assert summary["selected_series_per_horizon"] == {
        "Nadia": {"1": 1, "7": 1}, "Hooghly": {"1": 2, "7": 2},
    }
    assert summary["eligible_selected_series_windows"] == 36
    assert summary["ineligible_selected_series_windows"] == 0
    assert summary["forecast_pairs_by_district_horizon"]["Nadia"]["1"] > 0
    provenance = pd.read_csv(output / "source_provenance.csv")
    assert provenance.status.eq("verified").all()

    forecasts = pd.read_csv(output / "forecast_level_results.csv")
    for _, group in forecasts.groupby(["district", "market_exact", "variety_exact", "horizon_days", "window_id"]):
        dates = [set(g.target_date) for _, g in group.groupby("method")]
        assert len(dates) == 2 and dates[0] == dates[1]
    assert pd.to_datetime(forecasts.target_date).max() <= COMMON_CUTOFF
    assert (pd.to_datetime(forecasts.latest_training_target)
        < pd.to_datetime(forecasts.origin_date) - pd.to_timedelta(forecasts.horizon_days, unit="D")).all()

    aggregate = pd.read_csv(output / "aggregate_metrics.csv")
    for district in ("Nadia", "Hooghly"):
        rows = aggregate.loc[aggregate.district.eq(district)]
        assert rows.aggregation.eq("pooled_within_district").any()
        assert rows.aggregation.eq("equal_weighted_series_mean").any()
    run_benchmark(output_dir=output)
    manifest_b = json.loads((output / "reproducibility_manifest.json").read_text())
    assert manifest_a["input_sha256"] == manifest_b["input_sha256"]
    assert manifest_a["output_sha256"] == manifest_b["output_sha256"]
    for name, expected in manifest_b["output_sha256"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == expected
