"""Curated, read-only summaries for approved district research artifacts."""

from __future__ import annotations

import json
import math
import re
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any

from django.conf import settings
from django.utils import timezone as django_timezone

from .serializers import ResearchBenchmarkSerializer, ResearchPilotSummarySerializer, ResearchProgressSerializer


FRESHNESS_LIMIT_DAYS = 30
REFRESH_INTERVAL_SECONDS = 300
MAX_ARTIFACT_BYTES = 2_000_000

# Paths are source-controlled allowlist entries. No request parameter can select a file.
PILOT_SOURCES = (
    {
        "district": "Nadia",
        "status": "Research and comparative experiments complete",
        "manifest": "pilots/nadia_onion/collection_manifest.json",
        "summary": "pilots/nadia_onion/market_intelligence/research_summary.json",
        "qualification": "pilots/nadia_onion/final_qualification_summary.json",
        "district_comparison": "pilots/purba_bardhaman_onion/district_comparison.json",
    },
    {
        "district": "Hooghly",
        "status": "Rolling-origin research complete",
        "manifest": "pilots/hooghly_onion/collection_manifest.json",
        "summary": "pilots/hooghly_onion/pilot_summary.json",
        "rolling_origin": "pilots/hooghly_onion/experiments/rolling_origin/experiment_summary.json",
    },
    {
        "district": "Purba Bardhaman",
        "status": "Data qualification complete; forecasting experiment not run",
        "manifest": "pilots/purba_bardhaman_onion/collection_manifest.json",
        "summary": "pilots/purba_bardhaman_onion/pilot_summary.json",
    },
)

BENCHMARK_PATH = "multi_district_benchmark/experiment_summary.json"


class ResearchArtifactError(ValueError):
    """An allowlisted research summary is missing or does not match its schema."""


def _read_approved_json(root: Path, relative_path: str) -> dict[str, Any]:
    root = root.resolve()
    path = (root / relative_path).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ResearchArtifactError("Approved summary path is outside the research root.") from exc
    if path.suffix != ".json" or not path.is_file():
        raise ResearchArtifactError("Approved research summary is unavailable.")
    if path.stat().st_size > MAX_ARTIFACT_BYTES:
        raise ResearchArtifactError("Approved research summary exceeds the size limit.")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ResearchArtifactError("Approved research summary is invalid.") from exc
    if not isinstance(value, dict):
        raise ResearchArtifactError("Approved research summary must be a JSON object.")
    return value


def _required_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ResearchArtifactError(f"Invalid numeric field in approved summary: {field}.")
    return value


def _required_date(value: Any, field: str) -> date:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ResearchArtifactError(f"Invalid date field in approved summary: {field}.")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ResearchArtifactError(f"Invalid date field in approved summary: {field}.") from exc
    return parsed


def _retrieval_date(manifest: dict[str, Any]) -> date:
    for field in ("acquisition_completed_at_utc", "retrieval_date_utc"):
        value = manifest.get(field)
        if isinstance(value, str):
            try:
                if "T" in value:
                    return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
                return date.fromisoformat(value)
            except ValueError:
                continue
    raise ResearchArtifactError("Approved collection manifest has no valid retrieval date.")


def _last_updated(manifest: dict[str, Any], summary: dict[str, Any]) -> str:
    candidates: list[datetime] = []
    for field in ("manifest_generated_at_utc", "acquisition_completed_at_utc"):
        raw = manifest.get(field)
        if isinstance(raw, str):
            try:
                parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                candidates.append(parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc))
            except ValueError:
                pass
    analysis_date = summary.get("analysis_date")
    if isinstance(analysis_date, str):
        try:
            candidates.append(datetime.combine(date.fromisoformat(analysis_date), time.min, tzinfo=timezone.utc))
        except ValueError:
            pass
    return max(candidates).isoformat() if candidates else ""


def _district_comparison_row(root: Path, relative_path: str, district: str) -> dict[str, Any]:
    artifact = _read_approved_json(root, relative_path)
    districts = artifact.get("districts")
    if not isinstance(districts, list):
        raise ResearchArtifactError("District comparison summary is invalid.")
    matches = [row for row in districts if isinstance(row, dict) and row.get("district") == district]
    if len(matches) != 1:
        raise ResearchArtifactError("District comparison entry is missing or ambiguous.")
    return matches[0]


def _unavailable_pilot(district: str, warning: str = "An approved research summary is unavailable or invalid.") -> dict[str, Any]:
    return {
        "district": district,
        "crop": "Onion",
        "status": "Research summary unavailable",
        "available": False,
        "source_retrieval_date": None,
        "unique_observation_count": None,
        "exact_market_count": None,
        "exact_variety_count": None,
        "historical_visualization": None,
        "one_day_research": None,
        "seven_day_research": None,
        "latest_observation_date": None,
        "freshness_status": "unknown",
        "days_since_latest_observation": None,
        "quality_warnings": [warning],
        "last_updated_at": None,
    }


def _quality_warnings(district: str, quality: dict[str, Any], summary: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    conflicts = quality.get("conflicting_observation_keys", quality.get("conflicting_keys", 0))
    duplicates = quality.get("exact_duplicate_extra_rows", 0)
    if isinstance(conflicts, int) and not isinstance(conflicts, bool) and conflicts > 0:
        warnings.append(f"{conflicts:,} conflicting observation keys were excluded from qualification.")
    if isinstance(duplicates, int) and not isinstance(duplicates, bool) and duplicates > 0:
        warnings.append(f"{duplicates:,} exact duplicate rows were removed from unique observations.")
    invalid_dates = quality.get("invalid_or_missing_dates", 0)
    invalid_ordering = quality.get("rows_with_invalid_price_ordering", 0)
    invalid_modal = quality.get("rows_with_nonpositive_modal_prices", 0)
    if any(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in (invalid_dates, invalid_ordering, invalid_modal)):
        warnings.append("The source quality report flags invalid dates or price values; inspect the research report for details.")
    if district == "Purba Bardhaman":
        freshness = summary.get("freshness_review", {})
        if isinstance(freshness, dict) and freshness.get("one_day_screen_eligible_and_fresh") == 0:
            warnings.append("No one-day eligible series met the per-series freshness screen.")
        if isinstance(freshness, dict) and freshness.get("seven_day_screen_eligible_and_fresh") == 0:
            warnings.append("No seven-day eligible series met the per-series freshness screen.")
    elif district == "Nadia":
        warnings.append("The common benchmark excludes Nadia observations after its 2025-11-05 cutoff.")
    if not warnings:
        warnings.append("Eligibility is a research screen, not evidence of forecast skill or production readiness.")
    return warnings[:8]


def _build_pilot(root: Path, source: dict[str, str], today: date) -> dict[str, Any]:
    district = source["district"]
    manifest = _read_approved_json(root, source["manifest"])
    summary = _read_approved_json(root, source["summary"])
    filters = manifest.get("filters")
    if not isinstance(filters, dict) or filters.get("district") != district or str(filters.get("commodity", "")).casefold() != "onion":
        raise ResearchArtifactError("Collection manifest does not match the approved district and crop.")
    if summary.get("district") != district or str(summary.get("crop", "")).casefold() != "onion":
        raise ResearchArtifactError("Pilot summary does not match the approved district and crop.")
    _required_date(summary.get("analysis_date"), "analysis_date")

    if district == "Nadia":
        summary_data = summary
        qualification = _read_approved_json(root, source["qualification"])
        comparison = _district_comparison_row(root, source["district_comparison"], district)
        unique_count = _required_int(comparison.get("unique_observations"), "unique_observations")
        market_count = _required_int(comparison.get("exact_market_labels"), "exact_market_labels")
        variety_count = _required_int(comparison.get("exact_varieties"), "exact_varieties")
        qualification_counts = {
            "historical": _required_int(comparison.get("visualization_eligible"), "visualization_eligible"),
            "reviewed": _required_int(comparison.get("exact_series_reviewed"), "exact_series_reviewed"),
            "one_day": _required_int(qualification.get("one_day_experiment_eligible"), "one_day_experiment_eligible"),
            "seven_day": _required_int(qualification.get("seven_day_experiment_eligible"), "seven_day_experiment_eligible"),
        }
        latest = _required_date(summary_data.get("latest_observation_date"), "latest_observation_date")
        quality = {"conflicting_keys": _required_int(qualification.get("conflicting_keys"), "conflicting_keys"),
                   "exact_duplicate_extra_rows": _required_int(comparison.get("exact_duplicate_extra_rows"), "exact_duplicate_extra_rows")}
    else:
        summary_data = summary
        counts = summary.get("qualification_counts")
        quality = summary.get("quality")
        coverage = summary.get("date_coverage")
        if not isinstance(counts, dict) or not isinstance(quality, dict) or not isinstance(coverage, dict):
            raise ResearchArtifactError("Pilot summary is missing required sections.")
        qualification_counts = {
            "historical": _required_int(counts.get("historical_visualization_eligible"), "historical_visualization_eligible"),
            "reviewed": _required_int(counts.get("exact_series_reviewed"), "exact_series_reviewed"),
            "one_day": _required_int(counts.get("one_day_forecasting_research_eligible"), "one_day_forecasting_research_eligible"),
            "seven_day": _required_int(counts.get("seven_day_forecasting_research_eligible"), "seven_day_forecasting_research_eligible"),
        }
        unique_count = _required_int(summary.get("unique_observations_after_exact_deduplication"), "unique_observations_after_exact_deduplication")
        market_count = _required_int(summary.get("exact_market_label_count"), "exact_market_label_count")
        variety_count = _required_int(summary.get("exact_variety_count"), "exact_variety_count")
        latest = _required_date(coverage.get("latest"), "date_coverage.latest")
        for field in ("conflicting_observation_keys", "exact_duplicate_extra_rows"):
            _required_int(quality.get(field), field)

    if latest > today:
        raise ResearchArtifactError("Latest observation date is in the future.")
    for count in qualification_counts.values():
        if count > qualification_counts["reviewed"]:
            raise ResearchArtifactError("Eligibility count exceeds the number of reviewed series.")
    retrieval = _retrieval_date(manifest)
    age = (today - latest).days
    warnings = _quality_warnings(district, quality, summary_data)
    result = {
        "district": district,
        "crop": "Onion",
        "status": source["status"],
        "available": True,
        "source_retrieval_date": retrieval.isoformat(),
        "unique_observation_count": unique_count,
        "exact_market_count": market_count,
        "exact_variety_count": variety_count,
        "historical_visualization": {"eligible_count": qualification_counts["historical"], "reviewed_count": qualification_counts["reviewed"]},
        "one_day_research": {"eligible_count": qualification_counts["one_day"], "reviewed_count": qualification_counts["reviewed"]},
        "seven_day_research": {"eligible_count": qualification_counts["seven_day"], "reviewed_count": qualification_counts["reviewed"]},
        "latest_observation_date": latest.isoformat(),
        "freshness_status": "fresh" if age <= FRESHNESS_LIMIT_DAYS else "stale",
        "days_since_latest_observation": age,
        "quality_warnings": warnings,
        "last_updated_at": _last_updated(manifest, summary_data),
    }
    serializer = ResearchPilotSummarySerializer(data=result)
    if not serializer.is_valid():
        raise ResearchArtifactError("Pilot summary failed response validation.")
    return serializer.validated_data


def _build_benchmark(root: Path) -> dict[str, Any] | None:
    try:
        artifact = _read_approved_json(root, BENCHMARK_PATH)
        win_rates = artifact.get("district_persistence_win_rates")
        if not isinstance(win_rates, list):
            raise ResearchArtifactError("Benchmark win rates are invalid.")
        curated_rates = []
        for item in win_rates:
            if not isinstance(item, dict) or item.get("district") not in {"Nadia", "Hooghly"}:
                raise ResearchArtifactError("Benchmark district summary is invalid.")
            horizon = _required_int(item.get("horizon_days"), "horizon_days")
            if horizon not in (1, 7):
                raise ResearchArtifactError("Benchmark horizon is invalid.")
            wins = _required_int(item.get("persistence_mae_wins"), "persistence_mae_wins")
            total = _required_int(item.get("series_windows"), "series_windows")
            if wins > total:
                raise ResearchArtifactError("Benchmark win count exceeds its denominator.")
            rate = item.get("mae_win_rate")
            if not isinstance(rate, (int, float)) or isinstance(rate, bool) or not math.isfinite(rate) or not 0 <= rate <= 1:
                raise ResearchArtifactError("Benchmark win rate is invalid.")
            curated_rates.append({"district": item["district"], "horizon_days": horizon, "wins": wins, "series_windows": total,
                                  "win_rate": rate})
        selected = artifact.get("selected_series_per_horizon")
        if not isinstance(selected, dict):
            raise ResearchArtifactError("Benchmark series selection is invalid.")
        curated_selected: dict[str, dict[str, int]] = {}
        for district in ("Nadia", "Hooghly"):
            district_values = selected.get(district)
            if not isinstance(district_values, dict):
                raise ResearchArtifactError("Benchmark series selection is invalid.")
            curated_selected[district] = {
                horizon: _required_int(district_values.get(horizon), f"selected_series_per_horizon.{district}.{horizon}")
                for horizon in ("1", "7")
            }
        window_count = _required_int(artifact.get("window_count"), "window_count")
        evaluated_count = _required_int(artifact.get("eligible_selected_series_windows"), "eligible_selected_series_windows")
        analysis_date = _required_date(artifact.get("analysis_date"), "analysis_date")
        if artifact.get("production_integration") is not False:
            raise ResearchArtifactError("Benchmark production-isolation status is invalid.")
        if artifact.get("methods") != ["persistence", "training_median"]:
            raise ResearchArtifactError("Benchmark methods are invalid.")
        result = {
            "status": "completed",
            "analysis_date": analysis_date.isoformat(),
            "window_count": window_count,
            "evaluated_series_windows": evaluated_count,
            "selected_series_per_horizon": curated_selected,
            "persistence_mae_win_rates": curated_rates,
            "production_integration": False,
            "limitations": [
                "The benchmark covers three exact series across six chronological windows.",
                "Nadia observations after the common evaluation cutoff were excluded.",
                "This research benchmark does not represent production model performance.",
            ],
        }
        serializer = ResearchBenchmarkSerializer(data=result)
        if not serializer.is_valid():
            raise ResearchArtifactError("Benchmark summary failed response validation.")
        return serializer.validated_data
    except ResearchArtifactError:
        return None


def build_research_progress(*, project_root: Path | None = None, today: date | None = None) -> dict[str, Any]:
    """Build an allowlisted response from fixed summary files, never raw data."""
    project_root = Path(project_root or settings.PROJECT_ROOT).resolve()
    research_root = project_root / "research" / "west_bengal"
    today = today or django_timezone.localdate()
    pilots = []
    for source in PILOT_SOURCES:
        try:
            pilots.append(_build_pilot(research_root, source, today))
        except (ResearchArtifactError, OSError, TypeError, ValueError):
            pilots.append(_unavailable_pilot(source["district"]))

    benchmark = _build_benchmark(research_root)
    milestones = [
        {"id": "nadia-acquisition", "label": "Nadia–Onion data acquisition", "date": pilots[0]["source_retrieval_date"], "status": "complete" if pilots[0]["available"] else "unavailable"},
        {"id": "hooghly-acquisition", "label": "Hooghly–Onion data qualification", "date": pilots[1]["source_retrieval_date"], "status": "complete" if pilots[1]["available"] else "unavailable"},
        {"id": "benchmark", "label": "Nadia–Hooghly baseline benchmark", "date": benchmark["analysis_date"] if benchmark else None, "status": "complete" if benchmark else "unavailable"},
        {"id": "purba-qualification", "label": "Purba Bardhaman–Onion qualification", "date": pilots[2]["source_retrieval_date"], "status": "complete" if pilots[2]["available"] else "unavailable"},
        {"id": "purba-experiment", "label": "Purba Bardhaman controlled forecasting experiment", "date": None, "status": "not_started"},
    ]
    response = {
        "refreshed_at": django_timezone.now().isoformat(),
        "refresh_interval_seconds": REFRESH_INTERVAL_SECONDS,
        "pilots": pilots,
        "benchmark": benchmark,
        "milestones": milestones,
    }
    serializer = ResearchProgressSerializer(data=response)
    if not serializer.is_valid():
        # Fail closed: never return raw artifact values when the output schema is wrong.
        safe_response = {
            "refreshed_at": django_timezone.now().isoformat(),
            "refresh_interval_seconds": REFRESH_INTERVAL_SECONDS,
            "pilots": [_unavailable_pilot(source["district"]) for source in PILOT_SOURCES],
            "benchmark": None,
            "milestones": [{"id": "research-summary", "label": "Research summaries", "date": None, "status": "unavailable"}],
        }
        safe_serializer = ResearchProgressSerializer(data=safe_response)
        safe_serializer.is_valid(raise_exception=True)
        return safe_serializer.validated_data
    return serializer.validated_data
