"""Tests for the read-only curated research progress endpoint."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from datetime import date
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

from .research_progress import build_research_progress
from .serializers import ResearchPilotSummarySerializer


def _write_json(root: Path, relative_path: str, value) -> Path:
    path = root / "research" / "west_bengal" / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _fixture_root(root: Path) -> list[Path]:
    generated = []
    generated.append(_write_json(root, "pilots/nadia_onion/collection_manifest.json", {
        "acquisition_completed_at_utc": "2026-01-10T12:00:00+00:00",
        "manifest_generated_at_utc": "2026-01-10T12:01:00+00:00",
        "filters": {"district": "Nadia", "commodity": "Onion", "state": "West Bengal"},
    }))
    generated.append(_write_json(root, "pilots/nadia_onion/market_intelligence/research_summary.json", {
        "district": "Nadia", "crop": "Onion", "analysis_date": "2026-01-11",
        "latest_observation_date": "2026-01-09",
    }))
    generated.append(_write_json(root, "pilots/nadia_onion/final_qualification_summary.json", {
        "one_day_experiment_eligible": 2, "seven_day_experiment_eligible": 1, "conflicting_keys": 3,
    }))
    generated.append(_write_json(root, "pilots/purba_bardhaman_onion/district_comparison.json", {
        "districts": [{
            "district": "Nadia", "unique_observations": 100, "exact_market_labels": 4,
            "exact_varieties": 2, "visualization_eligible": 3, "exact_series_reviewed": 5,
            "exact_duplicate_extra_rows": 7,
        }],
    }))

    for district, folder, retrieval, latest, markets, varieties in (
        ("Hooghly", "hooghly_onion", "2026-01-12", "2026-01-10", 5, 4),
        ("Purba Bardhaman", "purba_bardhaman_onion", "2026-01-13", "2026-01-11", 3, 2),
    ):
        generated.append(_write_json(root, f"pilots/{folder}/collection_manifest.json", {
            "acquisition_completed_at_utc": f"{retrieval}T12:00:00+00:00",
            "filters": {"district": district, "commodity": "Onion", "state": "West Bengal"},
        }))
        generated.append(_write_json(root, f"pilots/{folder}/pilot_summary.json", {
            "district": district, "crop": "Onion", "analysis_date": retrieval,
            "retrieval_date_utc": retrieval,
            "date_coverage": {"first": "2020-01-01", "latest": latest},
            "unique_observations_after_exact_deduplication": 80,
            "exact_market_label_count": markets, "exact_variety_count": varieties,
            "qualification_counts": {
                "exact_series_reviewed": 6, "historical_visualization_eligible": 4,
                "one_day_forecasting_research_eligible": 2, "seven_day_forecasting_research_eligible": 1,
            },
            "quality": {"conflicting_observation_keys": 0, "exact_duplicate_extra_rows": 2},
            "freshness_review": {"one_day_screen_eligible_and_fresh": 1, "seven_day_screen_eligible_and_fresh": 0},
        }))

    generated.append(_write_json(root, "multi_district_benchmark/experiment_summary.json", {
        "analysis_date": "2026-01-14", "window_count": 2, "eligible_selected_series_windows": 4,
        "production_integration": False,
        "methods": ["persistence", "training_median"],
        "selected_series_per_horizon": {"Nadia": {"1": 1, "7": 1}, "Hooghly": {"1": 1, "7": 1}},
        "district_persistence_win_rates": [
            {"district": d, "horizon_days": h, "persistence_mae_wins": 1, "series_windows": 1, "mae_win_rate": 1.0}
            for d in ("Nadia", "Hooghly") for h in (1, 7)
        ],
    }))
    return generated


class ResearchProgressTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.project_root = Path(self.temp_dir.name)
        self.artifacts = _fixture_root(self.project_root)
        self.override = override_settings(PROJECT_ROOT=self.project_root)
        self.override.enable()
        self.addCleanup(self.override.disable)
        self.client = APIClient()

    def test_serialized_response_contains_only_curated_pilot_fields(self):
        result = build_research_progress(project_root=self.project_root, today=date(2026, 1, 15))
        self.assertEqual([pilot["district"] for pilot in result["pilots"]], ["Nadia", "Hooghly", "Purba Bardhaman"])
        nadia = result["pilots"][0]
        self.assertEqual(nadia["unique_observation_count"], 100)
        self.assertEqual(nadia["one_day_research"]["eligible_count"], 2)
        self.assertNotIn("source_dataset", nadia)
        self.assertNotIn("credential_source", nadia)
        self.assertEqual(result["benchmark"]["evaluated_series_windows"], 4)

    def test_missing_and_invalid_pilot_artifacts_are_unavailable_without_leaking_details(self):
        missing = self.project_root / "research/west_bengal/pilots/hooghly_onion/pilot_summary.json"
        missing.unlink()
        result = build_research_progress(project_root=self.project_root, today=date(2026, 1, 15))
        hooghly = next(p for p in result["pilots"] if p["district"] == "Hooghly")
        self.assertFalse(hooghly["available"])
        self.assertIn("unavailable or invalid", hooghly["quality_warnings"][0])

        missing.write_text('{"district": "Hooghly", "credential_source": "secret"', encoding="utf-8")
        result = build_research_progress(project_root=self.project_root, today=date(2026, 1, 15))
        hooghly = next(p for p in result["pilots"] if p["district"] == "Hooghly")
        self.assertFalse(hooghly["available"])
        self.assertNotIn("secret", json.dumps(hooghly))

    def test_endpoint_is_read_only_ignores_path_parameters_and_rejects_writes(self):
        before = {path: path.read_bytes() for path in self.artifacts}
        response = self.client.get("/api/research/progress/?path=/etc/passwd&file=../../.env")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["success"])
        self.assertEqual(response.json()["data"]["pilots"][0]["unique_observation_count"], 100)
        self.assertEqual({path: path.read_bytes() for path in self.artifacts}, before)
        self.assertEqual(self.client.post("/api/research/progress/", {"path": "/etc/passwd"}).status_code, 405)

    def test_malformed_response_values_fail_serializer_validation(self):
        payload = {
            "district": "Nadia", "crop": "Onion", "status": "Complete", "available": True,
            "source_retrieval_date": "2026-01-10", "unique_observation_count": -1,
            "exact_market_count": 1, "exact_variety_count": 1,
            "historical_visualization": {"eligible_count": 1, "reviewed_count": 1},
            "one_day_research": {"eligible_count": 1, "reviewed_count": 1},
            "seven_day_research": {"eligible_count": 1, "reviewed_count": 1},
            "latest_observation_date": "2026-01-09", "freshness_status": "fresh",
            "days_since_latest_observation": 1, "quality_warnings": [], "last_updated_at": "2026-01-11T00:00:00Z",
        }
        serializer = ResearchPilotSummarySerializer(data=payload)
        self.assertFalse(serializer.is_valid())
        self.assertIn("unique_observation_count", serializer.errors)
