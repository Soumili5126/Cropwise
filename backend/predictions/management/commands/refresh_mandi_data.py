"""Refresh raw and processed mandi price datasets from data.gov.in."""
from __future__ import annotations

import logging
import os

from django.core.management.base import BaseCommand, CommandError

from ml_engine.data_collection.refresh_pipeline import refresh_mandi_data
from ml_engine.preprocessing.preprocess_mandi_data import CROPS
from predictions.monitoring import evaluate_new_observations
from django.conf import settings

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = "Collect recent Kolkata mandi prices and atomically refresh cleaned, feature, and prepared training datasets."

    def add_arguments(self, parser):
        parser.add_argument("--commodities", nargs="+", choices=CROPS, default=list(CROPS))
        parser.add_argument(
            "--days", type=int, default=int(os.getenv("MANDI_REFRESH_DAYS", "14")),
            help="Number of recent arrival dates to request (default: MANDI_REFRESH_DAYS or 14).",
        )
        parser.add_argument("--dry-run", action="store_true", help="Fetch and validate without publishing datasets.")

    def handle(self, *args, **options):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
        try:
            summary = refresh_mandi_data(
                commodities=options["commodities"], days=options["days"], dry_run=options["dry_run"],
            )
        except (ValueError, OSError) as exc:
            raise CommandError(str(exc)) from exc
        for key, default in (("records_rejected", 0), ("records_processed", 0), ("duration_seconds", "unknown")):
            summary.setdefault(key, default)
        if summary["status"] in {"success", "partial_success"} and not options["dry_run"] and summary.get("observations_available_at"):
            added = [
                observation
                for crop_data in summary["crops"].values()
                for observation in crop_data.get("added_observation_keys", [])
            ]
            if added:
                try:
                    monitoring = evaluate_new_observations(
                        added, summary["observations_available_at"], settings.ML_ENGINE_PROCESSED_DIR,
                    )
                    summary["monitoring"] = monitoring
                    logger.info("Forecast reconciliation summary %s", monitoring)
                except Exception:
                    # Data publication succeeded; monitoring reconciliation is a separate best-effort stage.
                    logger.exception("Could not reconcile new actual observations with forecast records.")
                    summary["warnings"].append("Forecast reconciliation failed; pending forecasts remain unchanged.")
        self.stdout.write(f"Refresh status: {summary['status']}")
        self.stdout.write(
            "Fetched {records_fetched}; accepted {records_accepted}; exact duplicates removed "
            "{exact_duplicates_removed}; rejected {records_rejected}; processed {records_processed}; "
            "conflicting observation groups {conflicting_observation_groups}; "
            "new observation keys {records_added}; duration {duration_seconds}s.".format(**summary)
        )
        for crop, details in summary["crops"].items():
            self.stdout.write(
                f"{crop.title()}: fetched={details['records_fetched']}, accepted={details['records_accepted']}, "
                f"added={details['records_added']}, latest={details['latest_observation_date'] or 'unavailable'}"
            )
        feature = summary.get("feature_generation", {})
        prepared = summary.get("training_dataset_preparation", {})
        self.stdout.write(
            f"API collection: {summary.get('api_collection_status', 'unknown')}; "
            f"feature generation: {feature.get('status', 'unknown')} "
            f"({feature.get('crops_generated', 0)} crops); training preparation: "
            f"{prepared.get('status', 'unknown')} "
            f"({prepared.get('csvs_regenerated', 0)} CSVs, "
            f"{prepared.get('target_rows_added', 0)} target rows added, "
            f"{prepared.get('validation_failures', 0)} validation failures)."
        )
        for warning in summary["warnings"]:
            self.stderr.write(self.style.WARNING(f"Warning: {warning}"))
        for error in summary["errors"]:
            self.stderr.write(self.style.ERROR(f"Error: {error}"))
        self.stdout.write(f"Processed CSV files updated: {len(summary['files_updated'])}")
        if summary.get("monitoring"):
            self.stdout.write(
                f"Monitoring: evaluated {summary['monitoring']['forecasts_evaluated']} forecasts from "
                f"{summary['monitoring']['observation_keys_checked']} new observation keys."
            )
        if summary["status"] == "failed":
            raise CommandError("Mandi data refresh failed; existing processed files were preserved.")
