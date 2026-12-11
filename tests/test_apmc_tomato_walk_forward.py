import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ml_engine.evaluation.apmc_tomato_walk_forward import run_walk_forward
from ml_engine.features.engineer_features import engineer_features


class MeanRegressor:
    def __init__(self, **kwargs):
        self.params = kwargs

    def fit(self, features, target, verbose=False):
        self.mean = float(np.mean(target))
        return self

    def predict(self, features):
        return np.repeat(self.mean, len(features))


def _features():
    rows = []
    for index in range(100):
        rows.append({
            "Arrival_Date": (date(2025, 1, 1) + timedelta(days=index)).isoformat(),
            "Commodity": "Tomato", "Market": "Sealdah Koley Market APMC", "Variety": "Other",
            "Min_Price": 95 + index, "Modal_Price": 100 + index + (index % 5),
            "Max_Price": 105 + index, "Source_Record_Count": 1,
        })
    return engineer_features(pd.DataFrame(rows))


def test_walk_forward_uses_expanding_embargoed_windows_and_paired_predictions(tmp_path):
    features_dir = tmp_path / "features"
    features_dir.mkdir()
    _features().to_csv(features_dir / "mandi_prices_tomato_features.csv", index=False)
    experiment_metadata = tmp_path / "parent_experiment.json"
    experiment_metadata.write_text(json.dumps({
        "crop": "tomato", "commodity": "Tomato", "market": "Sealdah Koley Market APMC",
        "variety": "Other", "horizon_days": 1,
        "split_dates": {"validation": {"end": "2025-03-10"}, "test": {"start": "2025-03-12"}},
        "selected_parameters": {"n_estimators": 2, "max_depth": 1, "learning_rate": 0.1},
    }), encoding="utf-8")

    result = run_walk_forward(
        features_dir=features_dir, experiment_metrics_path=experiment_metadata,
        output_dir=tmp_path / "walk_forward", windows=3, model_factory=MeanRegressor,
    )

    assert len(result["windows"]) == 3
    assert result["out_of_sample_observations"] == 29
    train_sizes = [fold["training_rows"] for fold in result["windows"]]
    assert train_sizes == sorted(train_sizes)
    for fold in result["windows"]:
        assert fold["embargo_verified"]
        assert pd.Timestamp(fold["training_latest_target_date"]) < pd.Timestamp(fold["evaluation_start"])
    predictions = pd.read_csv(tmp_path / "walk_forward" / "out_of_sample_predictions.csv")
    assert len(predictions) == 29
    assert predictions["Arrival_Date"].is_unique
    assert predictions["Market"].eq("Sealdah Koley Market APMC").all()
    assert result["aggregate_metrics_same_dates"]["persistence"]["MAE"] >= 0
    assert result["aggregate_metrics_same_dates"]["xgboost"]["MAE"] >= 0
    assert (tmp_path / "walk_forward" / "per_window_metrics.csv").is_file()
    assert (tmp_path / "walk_forward" / "evaluation_report.txt").is_file()
