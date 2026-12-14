"""API and data-integrity tests for the approved district observation explorer."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
import django
django.setup()

from django.test import override_settings
from rest_framework.test import APIClient

from .research_observations import build_observation_explorer, clear_observation_dataset_cache


class DistrictObservationExplorerTests(unittest.TestCase):
    def setUp(self):
        self.client = APIClient(HTTP_HOST="localhost")
        clear_observation_dataset_cache()

    def tearDown(self):
        clear_observation_dataset_cache()

    def test_all_supported_districts_return_manifest_verified_source_and_deduplicated_counts(self):
        expected = {
            "Nadia": (20141, 15791, 86),
            "Hooghly": (12400, 11100, 6),
            "Purba Bardhaman": (16786, 14146, 0),
        }
        for district, counts in expected.items():
            with self.subTest(district=district):
                response = self.client.get("/api/research/observations/", {"district": district, "page_size": 2})
                self.assertEqual(response.status_code, 200)
                payload = response.json()["data"]
                self.assertEqual(payload["district"], district)
                self.assertEqual(payload["summary"]["total_source_records"], counts[0])
                self.assertEqual(payload["summary"]["unique_observations_after_exact_deduplication"], counts[1])
                self.assertEqual(payload["summary"]["conflicting_observation_count"], counts[2])
                self.assertEqual(len(payload["observations"]), 2)
                self.assertEqual(payload["source_metadata"]["price_unit"], "INR/quintal")

    def test_district_catalog_comes_from_backend_and_is_read_only(self):
        response = self.client.get("/api/research/observations/")
        self.assertEqual(response.status_code, 200)
        rows = response.json()["data"]["districts"]
        self.assertEqual([row["district"] for row in rows], ["Nadia", "Hooghly", "Purba Bardhaman"])
        self.assertTrue(all(row["available"] for row in rows))
        self.assertEqual(self.client.post("/api/research/observations/", {"district": "Nadia"}).status_code, 405)
        self.assertEqual(self.client.get("/api/research/observations/?path=/etc/passwd").status_code, 400)

    def test_exact_market_variety_and_date_filters_are_applied_without_merging_labels(self):
        params = {
            "district": "Hooghly", "commodity": "Onion", "market": "Champadanga APMC",
            "variety": "Nasik", "start_date": "2024-01-01", "end_date": "2024-12-31", "page_size": 100,
        }
        response = self.client.get("/api/research/observations/", params)
        self.assertEqual(response.status_code, 200)
        payload = response.json()["data"]
        self.assertTrue(all(row["market"] == "Champadanga APMC" for row in payload["observations"]))
        self.assertTrue(all(row["variety"] == "Nasik" for row in payload["observations"]))
        self.assertTrue(all("2024-01-01" <= row["observation_date"] <= "2024-12-31" for row in payload["observations"]))
        self.assertIn("Champadanga", payload["options"]["markets"])
        self.assertIn("Champadanga APMC", payload["options"]["markets"])

    def test_conflict_variants_are_retained_and_marked_excluded(self):
        response = self.client.get("/api/research/observations/", {
            "district": "Nadia", "market": "Nadia", "variety": "Other",
            "start_date": "2025-01-18", "end_date": "2025-01-18", "page_size": 100,
        })
        self.assertEqual(response.status_code, 200)
        payload = response.json()["data"]
        self.assertEqual(payload["summary"]["conflicting_observation_count"], 1)
        conflicts = [row for row in payload["observations"] if row["conflict_status"] == "conflicted"]
        self.assertEqual(len(conflicts), 2)
        self.assertTrue(all(row["conflict_variant_count"] == 2 for row in conflicts))
        self.assertTrue(all(row["series_qualification"] == "historical_visualization_eligible" for row in conflicts))
        self.assertIsNone(payload["summary"]["average_modal_price"])
        self.assertEqual(payload["summary"]["average_modal_price_observation_count"], 0)

    def test_chart_requires_an_exact_series_and_uses_conflict_free_actual_points(self):
        broad = build_observation_explorer(district="Nadia")
        self.assertFalse(broad["chart"]["available"])
        self.assertIn("exact market and variety", broad["chart"]["reason"])
        exact = build_observation_explorer(district="Hooghly", market="Champadanga APMC", variety="Nasik", start_date=None, end_date=None)
        self.assertTrue(exact["chart"]["available"])
        self.assertTrue(all(row["market"] == "Champadanga APMC" and row["variety"] == "Nasik" for row in exact["chart"]["records"]))
        self.assertTrue(all(row["modal_price"] > 0 for row in exact["chart"]["records"]))

    def test_pagination_and_empty_results(self):
        first = self.client.get("/api/research/observations/", {"district": "Purba Bardhaman", "page": 1, "page_size": 3}).json()["data"]
        second = self.client.get("/api/research/observations/", {"district": "Purba Bardhaman", "page": 2, "page_size": 3}).json()["data"]
        self.assertEqual(first["pagination"]["total_records"], 14146)
        self.assertNotEqual(first["observations"], second["observations"])
        empty = self.client.get("/api/research/observations/", {
            "district": "Purba Bardhaman", "market": "Burdwan", "variety": "Nasik",
            "start_date": "1900-01-01", "end_date": "1900-01-02",
        }).json()["data"]
        self.assertEqual(empty["observations"], [])
        self.assertEqual(empty["summary"]["average_modal_price"], None)

    def test_invalid_filters_dates_ranges_and_pagination_are_rejected(self):
        cases = (
            ("?district=Unknown", 400),
            ("?district=Hooghly&market=Champadanga&variety=missing", 400),
            ("?district=Hooghly&start_date=2026-02-30", 400),
            ("?district=Hooghly&start_date=2026-12-01&end_date=2026-01-01", 400),
            ("?district=Hooghly&page=0", 400),
            ("?district=Hooghly&page_size=101", 400),
            ("?market=anything", 400),
        )
        for query, status_code in cases:
            with self.subTest(query=query):
                self.assertEqual(self.client.get(f"/api/research/observations/{query}").status_code, status_code)

    def test_missing_approved_dataset_fails_gracefully(self):
        with tempfile.TemporaryDirectory() as directory, override_settings(PROJECT_ROOT=Path(directory)):
            response = self.client.get("/api/research/observations/?district=Nadia")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "research_observations_unavailable")
        self.assertNotIn(directory, str(response.json()))


if __name__ == "__main__":
    unittest.main()
