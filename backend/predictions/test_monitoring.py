"""Forecast lifecycle and monitoring API tests use only local fixtures."""
from datetime import date, datetime, timedelta, timezone as dt_timezone
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from django.test import TestCase, override_settings
from django.utils import timezone
from rest_framework.test import APIClient

from ml_engine.prediction.exceptions import NoHistoricalObservationsError

from .models import ForecastRecord
from .monitoring import evaluate_new_observations, record_successful_forecast


def prediction(**updates):
    data = {
        "commodity": "potato", "market": "Market A", "variety": "Jyoti", "horizon_days": 1,
        "last_observed_date": "2026-12-01", "last_observed_price": 100,
        "predicted_price": 110, "model_type": "xgboost", "model_version": "test-v1",
        "data_freshness_status": "fresh",
    }
    data.update(updates)
    return data


class ForecastMonitoringTests(TestCase):
    def setUp(self):
        # pytest does not invoke Django TestCase's normal per-test database
        # flush unless pytest-django is installed; keep this suite isolated in
        # both pytest and Django's built-in test runner.
        ForecastRecord.objects.all().delete()
        # Hold the production past-target rule to a fixed date so this suite
        # remains deterministic as the wall clock advances.
        today = patch("predictions.monitoring.timezone.localdate", return_value=date(2026, 12, 1))
        today.start()
        self.addCleanup(today.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.processed = Path(self.temp.name)
        self.client = APIClient()
        self.actual_file("potato", [
            {"Arrival_Date": "2026-12-02", "Commodity": "Potato", "Market": "Market A", "Variety": "Jyoti", "Modal_Price": 100},
            {"Arrival_Date": "2026-12-02", "Commodity": "Potato", "Market": "Market A", "Variety": "Other", "Modal_Price": 200},
            {"Arrival_Date": "2026-12-02", "Commodity": "Potato", "Market": "Market A APMC", "Variety": "Jyoti", "Modal_Price": 300},
        ])

    def actual_file(self, crop, rows):
        pd.DataFrame(rows).to_csv(self.processed / f"mandi_prices_{crop}_cleaned.csv", index=False)

    def forecast(self, **updates):
        values = prediction()
        values.update(updates)
        record = record_successful_forecast(values)
        ForecastRecord.objects.filter(pk=record.pk).update(
            prediction_created_at=timezone.now() - timedelta(days=2),
        )
        record.refresh_from_db()
        return record

    def test_successful_prediction_recording_and_repeated_requests_are_distinct(self):
        first = record_successful_forecast(prediction())
        second = record_successful_forecast(prediction())
        self.assertNotEqual(first.pk, second.pk)
        self.assertEqual(ForecastRecord.objects.count(), 2)
        self.assertEqual(first.target_date, date(2026, 12, 2))
        self.assertEqual(first.baseline_predicted_price, 100)
        self.assertEqual(first.evaluation_status, ForecastRecord.EvaluationStatus.PENDING)

    def test_stale_forecasts_are_recorded_as_stale_and_old_targets_not_evaluable(self):
        record = record_successful_forecast(prediction(
            last_observed_date="2020-01-01", horizon_days=7,
            data_freshness_status="stale",
        ))
        self.assertEqual(record.target_date, date(2020, 1, 8))
        self.assertEqual(record.freshness_status, "stale")
        self.assertEqual(record.evaluation_status, ForecastRecord.EvaluationStatus.NOT_EVALUABLE)

    def test_prediction_api_records_success_but_monitor_storage_failure_does_not_break_response(self):
        result = prediction(last_observed_date="2026-02-01")
        with patch("predictions.views.get_prediction_service") as service:
            service.return_value.predict.return_value = result
            response = self.client.post("/api/predictions/", {
                "commodity": "potato", "market": "Market A", "variety": "Jyoti", "horizon_days": 1,
            }, format="json")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"], result)
        self.assertEqual(ForecastRecord.objects.count(), 1)

        with patch("predictions.views.get_prediction_service") as service, patch(
            "predictions.views.record_successful_forecast", side_effect=RuntimeError("db unavailable"),
        ):
            service.return_value.predict.return_value = result
            response = self.client.post("/api/predictions/", {
                "commodity": "potato", "market": "Market A", "variety": "Jyoti", "horizon_days": 1,
            }, format="json")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"], result)

    def test_failed_or_invalid_predictions_are_not_recorded(self):
        with patch("predictions.views.get_prediction_service") as service:
            service.return_value.predict.side_effect = NoHistoricalObservationsError("not successful")
            response = self.client.post("/api/predictions/", {
                "commodity": "potato", "market": "Market A", "variety": "Jyoti", "horizon_days": 1,
            }, format="json")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(ForecastRecord.objects.count(), 0)
        response = self.client.post("/api/predictions/", {
            "commodity": "potato", "market": "Market A", "variety": "Jyoti", "horizon_days": 3,
        }, format="json")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(ForecastRecord.objects.count(), 0)

    def test_exact_market_variety_and_date_matching_and_evaluates_once(self):
        matching = self.forecast()
        different_variety = self.forecast(variety="Other")
        apmc = self.forecast(market="Market A APMC")
        wrong_date = self.forecast()
        ForecastRecord.objects.filter(pk=wrong_date.pk).update(target_date=date(2026, 12, 3))
        wrong_date.refresh_from_db()
        future_created = self.forecast()
        ForecastRecord.objects.filter(pk=future_created.pk).update(
            prediction_created_at=timezone.now() + timedelta(minutes=1),
        )
        added = [{"commodity": "potato", "market": "Market A", "variety": "Jyoti", "date": "2026-12-02"}]
        result = evaluate_new_observations(added, timezone.now(), self.processed)
        self.assertEqual(result["forecasts_evaluated"], 1)
        matching.refresh_from_db()
        self.assertEqual(matching.actual_price, 100)
        self.assertEqual(matching.absolute_error, 10)
        self.assertEqual(matching.absolute_percentage_error, 10)
        self.assertEqual(matching.squared_error, 100)
        self.assertEqual(matching.baseline_absolute_error, 0)
        for remaining in (different_variety, apmc, wrong_date, future_created):
            remaining.refresh_from_db()
            self.assertEqual(remaining.evaluation_status, ForecastRecord.EvaluationStatus.PENDING)
        repeated = evaluate_new_observations(added, timezone.now(), self.processed)
        self.assertEqual(repeated["forecasts_evaluated"], 0)
        self.assertEqual(ForecastRecord.objects.filter(evaluation_status="evaluated").count(), 1)

    def test_preexisting_observation_is_not_scanned_as_a_new_actual(self):
        record = self.forecast()
        result = evaluate_new_observations([], timezone.now(), self.processed)
        record.refresh_from_db()
        self.assertEqual(result["forecasts_evaluated"], 0)
        self.assertEqual(record.evaluation_status, ForecastRecord.EvaluationStatus.PENDING)

    def test_actual_zero_has_no_percentage_error(self):
        self.actual_file("potato", [{
            "Arrival_Date": "2026-12-02", "Commodity": "Potato", "Market": "Market A",
            "Variety": "Jyoti", "Modal_Price": 0,
        }])
        record = self.forecast(predicted_price=20, last_observed_price=10, baseline_predicted_price=10)
        evaluate_new_observations([{"commodity": "potato", "market": "Market A", "variety": "Jyoti", "date": "2026-12-02"}], timezone.now(), self.processed)
        record.refresh_from_db()
        self.assertEqual(record.absolute_error, 20)
        self.assertIsNone(record.absolute_percentage_error)

    def test_metrics_compute_mae_rmse_mape_and_baseline_on_same_events(self):
        first = self.forecast(predicted_price=110, baseline_predicted_price=100)
        second = self.forecast(predicted_price=90, baseline_predicted_price=100)
        added = [{"commodity": "potato", "market": "Market A", "variety": "Jyoti", "date": "2026-12-02"}]
        evaluate_new_observations(added, timezone.now(), self.processed)
        response = self.client.get("/api/monitoring/metrics/", {
            "commodity": "potato", "market": "Market A", "variety": "Jyoti", "horizon_days": "1",
            "model_type": "xgboost", "start_date": "2026-12-02", "end_date": "2026-12-02",
        })
        self.assertEqual(response.status_code, 200)
        result = response.json()["data"]
        self.assertEqual(result["evaluated_forecasts"], 2)
        metric = result["metrics"][0]
        self.assertEqual(metric["evaluated_forecasts"], 2)
        self.assertAlmostEqual(metric["mae"], 10)
        self.assertAlmostEqual(metric["rmse"], 10)
        self.assertAlmostEqual(metric["mape"], 10)
        self.assertEqual(metric["baseline_comparison"]["mae"], 0)
        self.assertEqual(metric["baseline_comparison"]["rmse"], 0)
        self.assertEqual(metric["baseline_comparison"]["mape"], 0)

    def test_monitoring_summary_filters_counts_and_empty_state(self):
        self.forecast()
        response = self.client.get("/api/monitoring/summary/", {"commodity": "potato", "horizon_days": "1"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"]["total_forecasts"], 1)
        self.assertEqual(response.json()["data"]["pending_forecasts"], 1)
        empty = self.client.get("/api/monitoring/summary/", {"commodity": "tomato"})
        self.assertEqual(empty.json()["data"]["total_forecasts"], 0)
        empty_metrics = self.client.get("/api/monitoring/metrics/", {"commodity": "tomato"})
        self.assertEqual(empty_metrics.json()["data"]["metrics"], [])

    def test_monitoring_endpoints_validate_filters(self):
        invalid_horizon = self.client.get("/api/monitoring/summary/", {"horizon_days": "3"})
        invalid_date = self.client.get("/api/monitoring/metrics/", {"start_date": "2026-02-30"})
        reversed_range = self.client.get("/api/monitoring/summary/", {
            "start_date": "2026-02-03", "end_date": "2026-02-02",
        })
        self.assertEqual(invalid_horizon.status_code, 400)
        self.assertEqual(invalid_date.status_code, 400)
        self.assertEqual(reversed_range.status_code, 400)
