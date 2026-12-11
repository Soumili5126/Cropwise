"""Management command behavior without external API access."""
from unittest.mock import patch

from django.core.management import call_command, CommandError
from django.test import SimpleTestCase


def summary(status="success"):
    return {
        "status": status, "records_fetched": 4, "records_accepted": 3,
        "exact_duplicates_removed": 1, "conflicting_observation_groups": 1,
        "records_added": 2, "crops": {
            "potato": {"records_fetched": 4, "records_accepted": 3,
                       "records_added": 2, "latest_observation_date": "2026-11-25"},
        }, "warnings": [], "errors": [], "files_updated": ["cleaned.csv", "features.csv"],
        "api_collection_status": "success",
        "feature_generation": {"status": "success", "crops_generated": 1},
        "training_dataset_preparation": {
            "status": "success", "csvs_regenerated": 6, "target_rows_added": 11,
            "validation_failures": 0, "failed_crop_horizons": [],
        },
    }


class RefreshCommandTests(SimpleTestCase):
    @patch("predictions.management.commands.refresh_mandi_data.refresh_mandi_data")
    def test_passes_options_and_prints_refresh_summary(self, refresh, capsys=None):
        from io import StringIO
        output = StringIO()
        refresh.return_value = summary()
        call_command("refresh_mandi_data", "--commodities", "potato", "tomato", "--days", "21", "--dry-run", stdout=output)
        refresh.assert_called_once_with(commodities=["potato", "tomato"], days=21, dry_run=True)
        assert "Fetched 4; accepted 3" in output.getvalue()
        assert "latest=2026-11-25" in output.getvalue()
        assert "training preparation: success (6 CSVs, 11 target rows added" in output.getvalue()
        assert "/" not in output.getvalue().split("Processed CSV files updated:")[1]

    @patch("predictions.management.commands.refresh_mandi_data.refresh_mandi_data")
    def test_failed_refresh_returns_command_error(self, refresh):
        refresh.return_value = summary("failed")
        with self.assertRaises(CommandError):
            call_command("refresh_mandi_data", "--commodities", "onion")

    @patch("predictions.management.commands.refresh_mandi_data.refresh_mandi_data")
    def test_partial_success_is_reported_without_failing_command(self, refresh):
        from io import StringIO
        output = StringIO()
        refresh.return_value = summary("partial_success")
        call_command("refresh_mandi_data", "--commodities", "potato", "--dry-run", stdout=output)
        assert "Refresh status: partial_success" in output.getvalue()
