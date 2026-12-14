"""Coverage for curated research readiness assessments."""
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

from .research_readiness import build_research_readiness


class ResearchReadinessTests(unittest.TestCase):
    def test_assessment_uses_exact_series_and_keeps_dimensions_separate(self):
        result = build_research_readiness(project_root=PROJECT_ROOT)
        hooghly = next(row for row in result["districts"] if row["district"] == "Hooghly")
        self.assertEqual(hooghly["assessment_status"], "experiment_completed")
        self.assertEqual(len(hooghly["series"]), 23)
        nasik = next(row for row in hooghly["series"] if row["market"] == "Champadanga APMC" and row["variety"] == "Nasik")
        self.assertEqual(nasik["forecasting_research_eligibility"], {"1": "eligible", "7": "eligible"})
        self.assertIn("performance_stability", hooghly["dimensions"])
        self.assertNotEqual(hooghly["dimensions"]["production_integration"]["status"], "production_integrated")

    def test_missing_or_invalid_artifacts_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = build_research_readiness(project_root=root)
            self.assertTrue(all(row["assessment_status"] == "not_assessed" for row in result["districts"]))
            bad = root / "research/west_bengal/pilots/hooghly_onion/pilot_summary.json"
            bad.parent.mkdir(parents=True)
            bad.write_text('{"district":"Hooghly","crop":"Onion","credential":"never expose"', encoding="utf-8")
            result = build_research_readiness(project_root=root)
            hooghly = next(row for row in result["districts"] if row["district"] == "Hooghly")
            self.assertEqual(hooghly["assessment_status"], "not_assessed")
            self.assertNotIn("never expose", str(hooghly))

    def test_endpoint_is_read_only_and_ignores_arbitrary_path_parameters(self):
        client = APIClient()
        response = client.get("/api/research/readiness/?path=/etc/passwd")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["success"])
        self.assertEqual(client.post("/api/research/readiness/", {"path": "/etc/passwd"}).status_code, 405)

