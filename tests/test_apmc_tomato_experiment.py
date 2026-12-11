from datetime import date, timedelta

import pandas as pd

from ml_engine.evaluation.apmc_tomato_experiment import run_experiment


class MeanRegressor:
    def __init__(self, **kwargs):
        self.parameters = kwargs

    def fit(self, features, target, verbose=False):
        self.mean = float(pd.Series(target).mean())
        return self

    def predict(self, features):
        return [self.mean] * len(features)

    def save_model(self, path):
        with open(path, "w", encoding="utf-8") as stream:
            stream.write("test model artifact")


def _feature_rows():
    # 226 consecutive observations produce 225 exact 1-day targets. The
    # remaining 64 dates are isolated, matching the audited 225 target rows.
    dates = [date(2025, 11, 2) + timedelta(days=i) for i in range(226)]
    dates += [date(2027, 1, 1) + timedelta(days=3 * i) for i in range(64)]
    rows = []
    prices = [100.0 + i for i in range(len(dates))]
    for i, (day, price) in enumerate(zip(dates, prices)):
        rows.append({
            "Arrival_Date": day.isoformat(), "Commodity": "Tomato",
            "Market": "Sealdah Koley Market APMC", "Variety": "Other",
            "Min_Price": price - 5, "Modal_Price": price, "Max_Price": price + 5,
            "Source_Record_Count": 1, "previous_observation_price": prices[i - 1] if i else None,
            "price_7_days_earlier": prices[i - 7] if i >= 7 else None,
            "price_30_days_earlier": prices[i - 30] if i >= 30 else None,
            "rolling_mean_previous_7_days": price - 4,
            "rolling_mean_previous_30_days": price - 10,
            "year": day.year, "month": day.month, "day": day.day,
            "day_of_week": day.weekday(), "day_of_year": day.timetuple().tm_yday,
            "is_weekend": int(day.weekday() >= 5),
        })
    return pd.DataFrame(rows)


def test_isolated_apmc_experiment_uses_audited_split_and_same_test_rows(tmp_path):
    feature_dir = tmp_path / "features"
    feature_dir.mkdir()
    _feature_rows().to_csv(feature_dir / "mandi_prices_tomato_features.csv", index=False)
    result = run_experiment(
        features_dir=feature_dir,
        artifact_dir=tmp_path / "artifacts",
        report_dir=tmp_path / "reports",
        candidates=({"n_estimators": 2, "max_depth": 1, "learning_rate": 0.1},),
        model_factory=MeanRegressor,
    )

    assert result["status"] == "trained"
    assert result["split_counts"] == {"train": 156, "validation": 33, "test": 34}
    assert result["embargo_verified"]
    assert result["test_metrics_same_observations"]["test_observations"] == 34
    assert result["test_metrics_same_observations"]["persistence_baseline"]["MAE"] >= 0
    assert result["test_metrics_same_observations"]["xgboost"]["MAE"] >= 0
    assert "Arrival_Date" not in result["input_features"]
    assert not any("target_price_" in column for column in result["input_features"])
    assert (tmp_path / "artifacts" / "tomato_sealdah_apmc_other_1_day_xgboost.json").is_file()
    predictions = pd.read_csv(tmp_path / "reports" / "test_predictions.csv")
    assert len(predictions) == 34
    assert predictions["Market"].eq("Sealdah Koley Market APMC").all()
