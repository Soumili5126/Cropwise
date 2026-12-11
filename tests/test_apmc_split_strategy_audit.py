from datetime import date, timedelta

import pandas as pd

from ml_engine.evaluation.apmc_split_strategy_audit import assign_series_splits, build_split_strategy_audit


def _series(days=160):
    return pd.DataFrame({
        "Arrival_Date": [date(2025, 1, 1) + timedelta(days=i) for i in range(days)],
        "Commodity": "Potato",
        "Market": "Bara Bazar (Posta Bazar) APMC",
        "Variety": "Jyoti",
        "Modal_Price": [100 + i for i in range(days)],
    })


def test_per_series_split_is_chronological_and_embargoes_target_horizon():
    targets = _series()
    targets["target_price_1_day"] = targets["Modal_Price"].shift(-1)
    targets = targets.dropna().reset_index(drop=True)
    for horizon in (1, 7):
        labels, parts = assign_series_splits(targets, horizon)
        train_dates = targets.loc[labels.eq("train"), "Arrival_Date"]
        validation_dates = targets.loc[labels.eq("validation"), "Arrival_Date"]
        test_dates = targets.loc[labels.eq("test"), "Arrival_Date"]
        assert train_dates.max() < validation_dates.min() < test_dates.min()
        assert parts["train_target_max"] < parts["validation_boundary"]
        assert parts["validation_target_max"] < parts["test_boundary"]
        assert parts["same_date_single_split"]
        assert parts["purged_train"] >= horizon


def test_audit_reports_horizon_counts_and_insufficient_short_holdouts(tmp_path):
    feature_dir = tmp_path / "features"
    feature_dir.mkdir()
    _series().to_csv(feature_dir / "mandi_prices_potato_features.csv", index=False)
    result = build_split_strategy_audit(
        feature_dir,
        [("potato", "Bara Bazar (Posta Bazar) APMC", "Jyoti")],
    )
    assert set(result["Horizon_Days"]) == {1, 7}
    assert result["Per_Series_Training_Rows"].gt(30).all()
    assert result["Per_Series_Validation_Rows"].lt(30).all()
    assert result["Per_Series_Test_Rows"].lt(30).all()
    assert result["Horizon_Embargo_Valid"].all()
    assert result["Crop_Wide_Training_Rows"].eq(0).all()
