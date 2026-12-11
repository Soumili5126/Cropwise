import pandas as pd

from ml_engine.agriculture.hooghly_onion_rolling_origin import (
    EXPECTED_SERIES,
    define_windows,
    evaluate_rolling_origins,
)


FIELDS = [
    "Arrival_Date", "Commodity", "Commodity_Code", "District", "Grade", "Market",
    "Max_Price", "Min_Price", "Modal_Price", "State", "Variety",
]


def source_rows(days=240, start="2023-01-01"):
    rows = []
    dates = pd.date_range(start, periods=days, freq="D")
    for market, variety in EXPECTED_SERIES:
        for i, day in enumerate(dates):
            price = 1000 + i * 3 + (i % 7) * 11
            rows.append({
                "Arrival_Date": day.strftime("%d/%m/%Y"), "Commodity": "Onion", "Commodity_Code": "23",
                "District": "Hooghly", "Grade": "FAQ", "Market": market,
                "Max_Price": str(price + 100), "Min_Price": str(price - 100), "Modal_Price": str(price),
                "State": "West Bengal", "Variety": variety,
            })
    return pd.DataFrame(rows, columns=FIELDS)


def phase49_selection():
    return pd.DataFrame([
        {"horizon_days": horizon, "market_exact": market, "variety_exact": variety,
         "selected_for_experiment": True}
        for horizon in (1, 7) for market, variety in EXPECTED_SERIES
    ])


def run(source=None, **kwargs):
    conflicts = pd.DataFrame(columns=["arrival_date_exact", "market_exact", "variety_exact"])
    return evaluate_rolling_origins(
        source if source is not None else source_rows(), conflicts, phase49_selection(),
        window_start="2023-04-01", window_days=30, **kwargs,
    )


def test_exact_target_pair_requires_observed_calendar_day_and_conflicts_are_excluded():
    source = source_rows(100)
    source = source.loc[~(
        source.Market.eq(EXPECTED_SERIES[0][0])
        & pd.to_datetime(source.Arrival_Date, dayfirst=True).eq(pd.Timestamp("2023-04-02"))
    )].copy()
    conflicts = pd.DataFrame([{
        "arrival_date_exact": "03/04/2023", "market_exact": EXPECTED_SERIES[1][0],
        "variety_exact": EXPECTED_SERIES[1][1],
    }])
    assessment, forecasts, clean, _ = evaluate_rolling_origins(
        source, conflicts, phase49_selection(), window_start="2023-04-01", window_days=30,
        min_test_pairs=1,
    )
    first_market, first_variety = EXPECTED_SERIES[0]
    assert not ((clean.Market.eq(first_market)) & clean.Arrival_Date.eq(pd.Timestamp("2023-04-02"))).any()
    assert not ((forecasts.market_exact.eq(EXPECTED_SERIES[1][0])) & forecasts.target_date.eq("2023-04-03")).any()
    assert not assessment.empty


def test_horizon_embargo_and_no_future_training_information():
    assessment, forecasts, _, _ = run()
    assert assessment.window_status.eq("eligible").all()
    origin = pd.to_datetime(forecasts.origin_date)
    last_train_target = pd.to_datetime(forecasts.latest_training_target)
    horizon = pd.to_timedelta(forecasts.horizon_days, unit="D")
    assert (last_train_target < origin - horizon).all()
    assert (last_train_target < origin).all()

    chosen = forecasts.iloc[0]
    altered = source_rows()
    altered_dates = pd.to_datetime(altered.Arrival_Date, dayfirst=True)
    future = altered_dates.gt(pd.Timestamp(chosen.origin_date))
    altered.loc[future, "Modal_Price"] = "99999"
    altered.loc[future, "Min_Price"] = "99899"
    altered.loc[future, "Max_Price"] = "100099"
    _, changed_forecasts, _, _ = run(altered)
    matched = changed_forecasts.loc[
        changed_forecasts.window_id.eq(chosen.window_id)
        & changed_forecasts.horizon_days.eq(chosen.horizon_days)
        & changed_forecasts.market_exact.eq(chosen.market_exact)
        & changed_forecasts.variety_exact.eq(chosen.variety_exact)
        & changed_forecasts.origin_date.eq(chosen.origin_date)
        & changed_forecasts.method.eq("training_median")
    ].iloc[0]
    assert matched.forecast_price == chosen.training_median


def test_competing_methods_share_identical_target_dates():
    _, forecasts, _, _ = run()
    for _, group in forecasts.groupby(["window_id", "horizon_days", "market_exact", "variety_exact"]):
        sets = [set(g.target_date) for _, g in group.groupby("method")]
        assert len(sets) == 2
        assert sets[0] == sets[1]


def test_windows_are_chronological_non_overlapping_and_reproducible():
    a = define_windows("2023-08-28", "2023-04-01", 31)
    b = define_windows("2023-08-28", "2023-04-01", 31)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 5
    ends = pd.to_datetime(a.evaluation_end_exclusive)
    starts = pd.to_datetime(a.evaluation_start)
    assert (starts.iloc[1:].reset_index(drop=True) == ends.iloc[:-1].reset_index(drop=True)).all()
    assert starts.is_monotonic_increasing
    assert a.iloc[-1].partial_window


def test_insufficient_windows_are_reported_with_reasons():
    assessment, forecasts, _, _ = run(min_training_pairs=1000)
    assert assessment.window_status.eq("ineligible").all()
    assert assessment.ineligibility_reasons.str.contains("minimum embargo-safe training pairs").all()
    assert forecasts.empty


def test_unselected_phase49_series_is_reported_as_ineligible():
    selection = phase49_selection()
    mask = selection.market_exact.eq(EXPECTED_SERIES[0][0]) & selection.horizon_days.eq(1)
    selection.loc[mask, "selected_for_experiment"] = False
    source = source_rows()
    assessment, _, _, _ = evaluate_rolling_origins(
        source, pd.DataFrame(columns=["arrival_date_exact", "market_exact", "variety_exact"]),
        selection, window_start="2023-04-01", window_days=30,
    )
    ineligible = assessment.loc[assessment.market_exact.eq(EXPECTED_SERIES[0][0]) & assessment.horizon_days.eq(1)]
    assert ineligible.window_status.eq("ineligible").all()
    assert ineligible.ineligibility_reasons.str.contains("not selected for this horizon").all()
