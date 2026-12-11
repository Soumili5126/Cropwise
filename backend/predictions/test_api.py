"""API contract tests and a local integration check against the ML service."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django

django.setup()

import pandas as pd
from django.test import override_settings
from django.urls import resolve
from rest_framework.test import APIClient

from ml_engine.prediction.exceptions import (
    MissingModelArtifactError,
    NoHistoricalObservationsError,
    UnknownMarketError,
    UnknownVarietyError,
    UnsupportedCommodityError,
)
from ml_engine.prediction.prediction_service import DEFAULT_PROCESSED_DIR, DEFAULT_REGISTRY_PATH
from ml_engine.dataset_preparation.prepare_training_data import build_training_dataset
from ml_engine.features.engineer_features import engineer_features


class PredictionAPITests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        root = Path(self.temp_dir.name)
        processed = root / "processed"
        processed.mkdir()
        models = []
        for crop in ("potato", "tomato", "onion"):
            models.append({"crop": crop, "forecast_horizon_days": 1})
            frame = pd.DataFrame([
                {"Market": "Bara Bazar (Posta Bazar)", "Variety": "Jyoti", "Arrival_Date": "2025-01-02", "Commodity": crop.title(), "Min_Price": 95, "Modal_Price": 100, "Max_Price": 105, "Source_Record_Count": 1},
                {"Market": "Bara Bazar (Posta Bazar)", "Variety": "Other", "Arrival_Date": "2025-01-03", "Commodity": crop.title(), "Min_Price": 105, "Modal_Price": 110, "Max_Price": 115, "Source_Record_Count": 1},
                {"Market": "Bara Bazar (Posta Bazar)", "Variety": "Jyoti", "Arrival_Date": "2025-01-04", "Commodity": crop.title(), "Min_Price": 115, "Modal_Price": 120, "Max_Price": 125, "Source_Record_Count": 1},
                {"Market": "Bara Bazar (Posta Bazar) APMC", "Variety": "Jyoti", "Arrival_Date": "2025-01-03", "Commodity": crop.title(), "Min_Price": 195, "Modal_Price": 200, "Max_Price": 205, "Source_Record_Count": 1},
            ])
            frame.to_csv(processed / f"mandi_prices_{crop}_cleaned.csv", index=False)
        registry = root / "model_registry.json"
        registry.write_text(json.dumps({"models": models}), encoding="utf-8")
        self.settings_override = override_settings(
            ML_ENGINE_PROCESSED_DIR=processed,
            ML_ENGINE_REGISTRY_PATH=registry,
            ALLOWED_HOSTS=["testserver", "localhost", "127.0.0.1"],
        )
        self.settings_override.enable()
        self.addCleanup(self.settings_override.disable)
        self.client = APIClient()

    def test_health_endpoint(self):
        response = self.client.get("/api/health/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"]["status"], "ok")

    def test_prediction_endpoint_resolves_to_prediction_view(self):
        match = resolve("/api/predictions/")
        self.assertEqual(match.url_name, "predictions")
        self.assertEqual(match.func.view_class.__name__, "PredictionView")

    def test_commodities_endpoint_uses_registry(self):
        response = self.client.get("/api/commodities/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"]["commodities"], ["onion", "potato", "tomato"])

    def test_markets_endpoint_reads_cleaned_data_and_keeps_apmc_separate(self):
        response = self.client.get("/api/markets/", {"commodity": "potato"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"]["markets"], [
            "Bara Bazar (Posta Bazar)", "Bara Bazar (Posta Bazar) APMC",
        ])

    def test_varieties_endpoint_filters_the_exact_market_label(self):
        response = self.client.get("/api/varieties/", {
            "commodity": "potato", "market": "Bara Bazar (Posta Bazar) APMC",
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"]["varieties"], ["Jyoti"])

    def test_history_returns_sorted_actual_observations_and_metadata(self):
        response = self.client.get("/api/prices/history/", {
            "commodity": "potato", "market": "Bara Bazar (Posta Bazar)", "variety": "Jyoti",
        })
        self.assertEqual(response.status_code, 200)
        result = response.json()["data"]
        self.assertEqual(result["total_records"], 2)
        self.assertEqual(result["requested_date_range"], {"start_date": None, "end_date": None})
        self.assertEqual(result["latest_observation_date"], "2025-01-04")
        self.assertEqual([row["date"] for row in result["records"]], ["2025-01-02", "2025-01-04"])
        self.assertEqual(result["records"][0], {
            "date": "2025-01-02", "modal_price": 100.0, "min_price": 95.0, "max_price": 105.0,
            "commodity": "Potato", "market": "Bara Bazar (Posta Bazar)", "variety": "Jyoti",
            "price_unit": "INR/quintal",
        })

    def test_history_filters_exact_market_and_variety(self):
        base = {"commodity": "potato", "variety": "Jyoti"}
        regular = self.client.get("/api/prices/history/", {**base, "market": "Bara Bazar (Posta Bazar)"})
        apmc = self.client.get("/api/prices/history/", {**base, "market": "Bara Bazar (Posta Bazar) APMC"})
        other_variety = self.client.get("/api/prices/history/", {
            "commodity": "potato", "market": "Bara Bazar (Posta Bazar)", "variety": "Other",
        })
        self.assertEqual([row["market"] for row in regular.json()["data"]["records"]], [
            "Bara Bazar (Posta Bazar)", "Bara Bazar (Posta Bazar)",
        ])
        self.assertEqual(apmc.json()["data"]["total_records"], 1)
        self.assertEqual(apmc.json()["data"]["records"][0]["modal_price"], 200.0)
        self.assertEqual(other_variety.json()["data"]["total_records"], 1)
        self.assertEqual(other_variety.json()["data"]["records"][0]["variety"], "Other")

    def test_history_applies_inclusive_date_filters(self):
        response = self.client.get("/api/prices/history/", {
            "commodity": "potato", "market": "Bara Bazar (Posta Bazar)", "variety": "Jyoti",
            "start_date": "2025-01-03", "end_date": "2025-01-04",
        })
        result = response.json()["data"]
        self.assertEqual(response.status_code, 200)
        self.assertEqual(result["requested_date_range"], {
            "start_date": "2025-01-03", "end_date": "2025-01-04",
        })
        self.assertEqual([row["date"] for row in result["records"]], ["2025-01-04"])

    def test_history_rejects_missing_parameters_and_invalid_dates(self):
        missing = self.client.get("/api/prices/history/", {"commodity": "potato"})
        invalid = self.client.get("/api/prices/history/", {
            "commodity": "potato", "market": "Bara Bazar (Posta Bazar)", "variety": "Jyoti",
            "start_date": "2025-02-30",
        })
        reversed_range = self.client.get("/api/prices/history/", {
            "commodity": "potato", "market": "Bara Bazar (Posta Bazar)", "variety": "Jyoti",
            "start_date": "2025-01-04", "end_date": "2025-01-03",
        })
        self.assertEqual(missing.status_code, 400)
        self.assertEqual(missing.json()["error"]["code"], "invalid_query")
        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(invalid.json()["error"]["code"], "invalid_date")
        self.assertEqual(reversed_range.status_code, 400)
        self.assertEqual(reversed_range.json()["error"]["code"], "invalid_date_range")

    def test_history_empty_date_range_is_successful_and_does_not_invent_rows(self):
        response = self.client.get("/api/prices/history/", {
            "commodity": "potato", "market": "Bara Bazar (Posta Bazar)", "variety": "Jyoti",
            "end_date": "2024-12-31",
        })
        self.assertEqual(response.status_code, 200)
        result = response.json()["data"]
        self.assertEqual(result["total_records"], 0)
        self.assertIsNone(result["latest_observation_date"])
        self.assertEqual(result["records"], [])

    def test_data_monitoring_endpoints_return_safe_summary_history_and_exact_series(self):
        history = Path(self.temp_dir.name) / "processed" / "refresh_history.jsonl"
        history.write_text(json.dumps({
            "started_at": "2026-11-25T10:00:00+00:00", "ended_at": "2026-11-25T10:00:02+00:00",
            "duration_seconds": 2.0, "status": "partial_success", "commodities": ["potato"],
            "records_fetched": 4, "records_added": 2, "records_processed": 2,
            "errors": ["failed with api-key=do-not-show"], "files_updated": ["/private/path.csv"],
            "api_collection_status": "partial_success",
            "feature_generation": {"status": "success", "crops_generated": 1},
            "training_dataset_preparation": {
                "status": "success", "csvs_regenerated": 6, "target_rows_added": 2,
                "validation_failures": 0, "failed_crop_horizons": [],
            },
            "crops": {"potato": {"records_fetched": 4, "records_added": 2,
                                   "files_updated": ["/private/path.csv"]}},
        }) + "\n", encoding="utf-8")

        summary = self.client.get("/api/data-monitoring/summary/")
        history_response = self.client.get("/api/data-monitoring/refresh-history/", {"limit": 5})
        freshness = self.client.get("/api/data-monitoring/market-freshness/", {"commodity": "potato"})
        self.assertEqual(summary.status_code, 200)
        self.assertEqual(summary.json()["data"]["latest_refresh"]["status"], "partial_success")
        self.assertEqual(history_response.status_code, 200)
        body = json.dumps(history_response.json())
        self.assertNotIn("do-not-show", body)
        self.assertNotIn("/private/path.csv", body)
        self.assertIn('"csvs_regenerated": 6', body)
        self.assertIn('"feature_generation"', body)
        self.assertEqual(freshness.status_code, 200)
        series = freshness.json()["data"]["series"]
        labels = {row["Market"] for row in series}
        self.assertIn("Bara Bazar (Posta Bazar)", labels)
        self.assertIn("Bara Bazar (Posta Bazar) APMC", labels)

    def test_model_readiness_endpoint_returns_exact_series_and_split_counts(self):
        processed = Path(self.temp_dir.name) / "processed"
        features_dir = processed / "features"
        training_dir = processed / "training"
        features_dir.mkdir(exist_ok=True)
        training_dir.mkdir(exist_ok=True)
        for crop in ("potato", "tomato", "onion"):
            rows = [{
                "Arrival_Date": date.today() - timedelta(days=119 - index),
                "Commodity": crop.title(), "Market": market, "Variety": "Jyoti",
                "Min_Price": 95 + index, "Modal_Price": 100 + index, "Max_Price": 105 + index,
                "Source_Record_Count": 1,
            } for market in ("Market A", "Market A APMC") for index in range(120)]
            cleaned = pd.DataFrame(rows)
            cleaned.to_csv(processed / f"mandi_prices_{crop}_cleaned.csv", index=False)
            features = engineer_features(cleaned)
            features.to_csv(features_dir / f"mandi_prices_{crop}_features.csv", index=False)
            for horizon in (1, 7):
                targets, _ = build_training_dataset(features, horizon)
                targets.to_csv(training_dir / f"{crop}_{horizon}_day_training.csv", index=False)

        response = self.client.get("/api/data-monitoring/model-readiness/")
        self.assertEqual(response.status_code, 200)
        data = response.json()["data"]
        self.assertEqual(data["summary"]["series_count"], 6)
        self.assertEqual(data["summary"]["horizon_records"], 12)
        potato_markets = {
            (row["Market"], row["Horizon_Days"])
            for row in data["series"] if row["Crop"] == "potato"
        }
        self.assertIn(("Market A", 1), potato_markets)
        self.assertIn(("Market A APMC", 7), potato_markets)
        self.assertTrue(all({"Train_Rows", "Validation_Rows", "Test_Rows", "Readiness_Status"} <= set(row) for row in data["series"]))

    def test_model_readiness_endpoint_rejects_query_parameters(self):
        response = self.client.get("/api/data-monitoring/model-readiness/", {"commodity": "potato"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "invalid_query")

    def test_data_refresh_history_rejects_invalid_limit(self):
        response = self.client.get("/api/data-monitoring/refresh-history/", {"limit": "500"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "invalid_query")

    @patch("predictions.views.get_prediction_service")
    def test_valid_prediction_returns_complete_payload_and_preserves_stale_status(self, get_service):
        prediction = {
            "commodity": "potato", "market": "Bara Bazar (Posta Bazar)", "variety": "Jyoti",
            "horizon_days": 1, "last_observed_date": "2025-01-02", "last_observed_price": 100.0,
            "predicted_price": 100.0, "price_unit": "INR/quintal", "model_type": "persistence",
            "model_version": "test-v1", "data_freshness_status": "stale",
            "days_since_last_observation": 400, "stale_data_warning": "Observation is stale.",
            "status": "stale_data",
        }
        get_service.return_value.predict.return_value = prediction
        response = self.client.post("/api/predictions/", {
            "commodity": "potato", "market": "Bara Bazar (Posta Bazar)",
            "variety": "Jyoti", "horizon_days": 1,
        }, format="json")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"success": True, "data": prediction})
        self.assertEqual(get_service.return_value.predict.call_args.args, (
            "potato", "Bara Bazar (Posta Bazar)", "Jyoti", 1,
        ))

    @patch("predictions.views.get_prediction_service")
    def test_invalid_commodity_and_horizon_return_validation_errors(self, get_service):
        get_service.return_value.predict.side_effect = UnsupportedCommodityError("Unsupported commodity.")
        response = self.client.post("/api/predictions/", {
            "commodity": "carrot", "market": "Market", "variety": "Variety", "horizon_days": 1,
        }, format="json")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "unsupported_commodity")

        response = self.client.post("/api/predictions/", {
            "commodity": "potato", "market": "Market", "variety": "Variety", "horizon_days": 3,
        }, format="json")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "invalid_request")

    def test_missing_request_fields_and_invalid_json_are_consistent(self):
        response = self.client.post("/api/predictions/", {
            "commodity": "potato", "market": " ", "variety": "Jyoti", "horizon_days": 1,
        }, format="json")
        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.json()["success"])
        response = self.client.post("/api/predictions/", "{broken", content_type="application/json")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "parse_error")

    @patch("predictions.views.get_prediction_service")
    def test_market_variety_and_prediction_service_errors_map_to_http(self, get_service):
        test_cases = [
            (UnknownMarketError("Unknown market."), 404, "unknown_market"),
            (UnknownVarietyError("Unknown variety."), 404, "unknown_variety"),
            (NoHistoricalObservationsError("No history."), 404, "no_historical_observations"),
            (MissingModelArtifactError("Artifact missing."), 503, "missing_model_artifact"),
        ]
        for error, expected_status, expected_code in test_cases:
            with self.subTest(error=type(error).__name__):
                get_service.return_value.predict.side_effect = error
                response = self.client.post("/api/predictions/", {
                    "commodity": "potato", "market": "Market", "variety": "Variety", "horizon_days": 1,
                }, format="json")
                self.assertEqual(response.status_code, expected_status)
                self.assertEqual(response.json()["error"]["code"], expected_code)

    @unittest.skipUnless(
        (DEFAULT_PROCESSED_DIR / "mandi_prices_potato_cleaned.csv").is_file(),
        "Project cleaned crop datasets are not present.",
    )
    def test_local_integration_calls_real_prediction_service_with_current_catalog_data(self):
        from predictions.views import get_prediction_service

        get_prediction_service.cache_clear()
        self.addCleanup(get_prediction_service.cache_clear)
        with override_settings(
            ML_ENGINE_PROCESSED_DIR=DEFAULT_PROCESSED_DIR,
            ML_ENGINE_REGISTRY_PATH=DEFAULT_REGISTRY_PATH,
        ):
            response = self.client.post("/api/predictions/", {
                "commodity": "potato", "market": "Bara Bazar (Posta Bazar) APMC",
                "variety": "Jyoti", "horizon_days": 1,
            }, format="json")
        self.assertEqual(response.status_code, 200)
        payload = response.json()["data"]
        cleaned = pd.read_csv(DEFAULT_PROCESSED_DIR / "mandi_prices_potato_cleaned.csv")
        expected_last_date = pd.to_datetime(
            cleaned.loc[
                cleaned["Market"].eq("Bara Bazar (Posta Bazar) APMC")
                & cleaned["Variety"].eq("Jyoti"), "Arrival_Date",
            ]
        ).max().date().isoformat()
        self.assertEqual(payload["market"], "Bara Bazar (Posta Bazar) APMC")
        self.assertEqual(payload["last_observed_date"], expected_last_date)
        self.assertTrue({
            "predicted_price", "last_observed_price", "price_unit", "model_type",
            "model_version", "status", "data_freshness_status", "stale_data_warning",
        }.issubset(payload))
        self.assertEqual(payload["status"], "success")
        self.assertEqual(payload["data_freshness_status"], "fresh")
        self.assertGreater(payload["days_since_last_observation"], 0)
        self.assertIsNone(payload["stale_data_warning"])
