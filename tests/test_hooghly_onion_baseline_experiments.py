import hashlib
import json

import pandas as pd

from ml_engine.agriculture.hooghly_onion_baseline_experiments import (
    exact_target_pairs,
    prepare_conflict_free_observations,
    run_experiments,
    select_and_evaluate,
)

FIELDS = [
    "Arrival_Date", "Commodity", "Commodity_Code", "District", "Grade", "Market",
    "Max_Price", "Min_Price", "Modal_Price", "State", "Variety",
]


def make_source(n=300, market="Example APMC", variety="Nasik", start="2023-01-01"):
    rows = []
    for i, day in enumerate(pd.date_range(start, periods=n, freq="D")):
        price = 1000 + (i % 20) * 5
        rows.append({
            "Arrival_Date": day.strftime("%d/%m/%Y"), "Commodity": "Onion", "Commodity_Code": "23",
            "District": "Hooghly", "Grade": "FAQ", "Market": market,
            "Max_Price": str(price + 100), "Min_Price": str(price - 100), "Modal_Price": str(price),
            "State": "West Bengal", "Variety": variety,
        })
    return pd.DataFrame(rows, columns=FIELDS)


def qualification_rows(eligible=True):
    return {
        h: pd.DataFrame([{
            "market_exact": "Example APMC", "variety_exact": "Nasik",
            "predictive_experiment_eligible": eligible,
        }])
        for h in (1, 7)
    }


def run_selection(source, as_of="2023-10-27"):
    clean = prepare_conflict_free_observations(source)
    coverage = pd.DataFrame([{
        "market_exact": "Example APMC", "variety_exact": "Nasik",
        "largest_gap_days_between_observations": 1, "median_interval_days": 1.0,
    }])
    empty_conflicts = pd.DataFrame(columns=["arrival_date", "market_exact", "variety_exact"])
    return select_and_evaluate(
        source, empty_conflicts, coverage, qualification_rows(), as_of_date=as_of,
    )


def test_exact_series_and_conflict_exclusion_preserve_labels():
    source = make_source(40)
    source = pd.concat([source, pd.DataFrame([
        {**source.iloc[10].to_dict(), "Modal_Price": "9999"},
        {**source.iloc[2].to_dict(), "Market": "Example", "Modal_Price": "1250", "Min_Price": "1150", "Max_Price": "1350"},
    ])], ignore_index=True)
    conflicts = pd.DataFrame([{
        "arrival_date": "2023-01-11", "market_exact": "Example APMC", "variety_exact": "Nasik",
    }])
    clean = prepare_conflict_free_observations(source, conflicts)
    assert len(clean.loc[clean.Market.eq("Example APMC")]) == 39
    assert len(clean.loc[clean.Market.eq("Example")]) == 1
    assert set(clean.Market) == {"Example APMC", "Example"}


def test_target_matching_requires_observed_exact_calendar_date():
    source = make_source(1)
    source = pd.concat([source, make_source(1, start="2023-01-03")], ignore_index=True)
    source["Arrival_Date"] = pd.to_datetime(source.Arrival_Date, dayfirst=True)
    one_day = exact_target_pairs(source, 1)
    seven_day = exact_target_pairs(source, 7)
    assert one_day.empty
    assert seven_day.empty


def test_chronological_split_horizon_embargo_and_training_only_median():
    source = make_source()
    selection, forecasts, _, clean = run_selection(source)
    assert selection.selected_for_experiment.all()
    assert selection.split_embargo_valid.all()
    assert (selection.training_rows_after_embargo >= 30).all()
    assert (selection.validation_rows_after_embargo >= 30).all()
    assert (selection.test_rows_after_embargo >= 30).all()
    assert len(forecasts.loc[forecasts.method.eq("persistence")]) > 0

    # Altering only the late-period prices changes test outcomes but not the frozen training median.
    changed = source.copy()
    changed_dates = pd.to_datetime(changed.Arrival_Date, dayfirst=True)
    late = changed_dates >= changed_dates.sort_values().iloc[240]
    changed.loc[late, "Modal_Price"] = "7000"
    changed.loc[late, "Min_Price"] = "6900"
    changed.loc[late, "Max_Price"] = "7100"
    _, changed_forecasts, _, _ = run_selection(changed)
    medians_a = forecasts.loc[forecasts.method.eq("training_median"), "historical_baseline_train_median"].unique()
    medians_b = changed_forecasts.loc[changed_forecasts.method.eq("training_median"), "historical_baseline_train_median"].unique()
    assert len(medians_a) == len(medians_b) == 1
    assert medians_a[0] == medians_b[0]


def test_competing_methods_use_identical_test_dates():
    _, forecasts, pairs, _ = run_selection(make_source())
    for key, group in forecasts.groupby(["horizon_days", "market_exact", "variety_exact"]):
        date_sets = [set(zip(g.origin_date, g.target_date)) for _, g in group.groupby("method")]
        assert len(date_sets) == 2
        assert date_sets[0] == date_sets[1]
        pair_dates = set(zip(
            pairs.loc[pairs.horizon_days.eq(key[0]), "origin_date"],
            pairs.loc[pairs.horizon_days.eq(key[0]), "target_date"],
        ))
        assert date_sets[0].issubset(pair_dates)


def test_stale_series_is_excluded_with_explicit_reason():
    selection, forecasts, _, _ = run_selection(make_source(), as_of="2025-01-01")
    assert not selection.selected_for_experiment.any()
    assert selection.eligibility_and_selection_reasons.str.contains("stale latest observation").all()
    assert forecasts.empty


def test_runner_outputs_reproducible_hashes_and_metrics(tmp_path):
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    output = pilot / "experiments"
    source = make_source()
    source.to_csv(pilot / "historical_observations.csv", index=False)
    pd.DataFrame(columns=["arrival_date", "market_exact", "variety_exact"]).to_csv(pilot / "conflicting_observations.csv", index=False)
    pd.DataFrame([{
        "market_exact": "Example APMC", "variety_exact": "Nasik",
        "largest_gap_days_between_observations": 1, "median_interval_days": 1.0,
    }]).to_csv(pilot / "series_level_coverage.csv", index=False)
    for h in (1, 7):
        qualification_rows()[h].to_csv(pilot / f"horizon_{h}_day_readiness.csv", index=False)
    first = run_experiments(pilot, output, as_of_date="2023-10-27")
    manifest_a = json.loads((output / "reproducibility_manifest.json").read_text())
    second = run_experiments(pilot, output, as_of_date="2023-10-27")
    manifest_b = json.loads((output / "reproducibility_manifest.json").read_text())
    assert first["selected_series_by_horizon"] == second["selected_series_by_horizon"] == {"1": 1, "7": 1}
    assert manifest_a["input_sha256"] == manifest_b["input_sha256"]
    assert manifest_a["output_sha256"] == manifest_b["output_sha256"]
    for filename, digest in manifest_b["output_sha256"].items():
        assert hashlib.sha256((output / filename).read_bytes()).hexdigest() == digest
    assert (output / "largest_forecast_errors.csv").is_file()
