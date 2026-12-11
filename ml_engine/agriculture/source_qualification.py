"""Research-only qualification helpers for agricultural source comparisons.

This module has no production prediction or data-refresh integration. It keeps
source identity, units, date semantics and availability evidence explicit.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
from typing import Any, Mapping


SOURCE_CLASSES = {
    "suitable_for_descriptive_research",
    "potentially_suitable_for_historical_feature_research",
    "potentially_suitable_for_forecasting_experiments",
    "not_suitable_with_current_metadata",
}


@dataclass(frozen=True)
class SourceProfile:
    source_id: str
    name: str
    official_status: str
    dataset_coverage: str
    geographic_coverage: str
    crop_coverage: str
    historical_period: str
    measurement_unit: str | None
    unit_evidence: str
    variety_availability: str
    date_semantics: str
    publication_timestamp: str
    access: str
    update_frequency: str
    licensing: str
    limitations: str
    source_class: str
    availability_evidence: str = "not_verified"


def validate_profile(profile: SourceProfile | Mapping[str, Any]) -> list[str]:
    """Return metadata errors without filling unknown fields from convention."""
    values = asdict(profile) if isinstance(profile, SourceProfile) else dict(profile)
    errors: list[str] = []
    required = (
        "source_id", "name", "official_status", "dataset_coverage",
        "geographic_coverage", "crop_coverage", "historical_period",
        "unit_evidence", "variety_availability", "date_semantics",
        "publication_timestamp", "access", "update_frequency", "licensing",
        "limitations", "source_class", "availability_evidence",
    )
    for field in required:
        if not str(values.get(field, "")).strip():
            errors.append(f"{field} is required")
    if values.get("source_class") not in SOURCE_CLASSES:
        errors.append("source_class is not recognized")
    unit = values.get("measurement_unit")
    if unit is not None and not str(unit).strip():
        errors.append("measurement_unit must be null or a non-empty explicit unit")
    if values.get("availability_evidence") not in {
        "not_verified", "verified_row_level_timestamp", "verified_archived_issue_time"
    }:
        errors.append("availability_evidence is not recognized")
    if values.get("source_class") == "potentially_suitable_for_forecasting_experiments":
        if not unit or values.get("availability_evidence") != "verified_archived_issue_time":
            errors.append("forecast experiment class requires an explicit unit and verified issue-time evidence")
    if values.get("source_class") == "potentially_suitable_for_historical_feature_research" and not unit:
        errors.append("historical feature class requires an explicit measurement unit")
    return errors


def classify_profile(profile: SourceProfile) -> str:
    """Conservatively assign a source class using documented evidence only."""
    if validate_profile(profile):
        return "not_suitable_with_current_metadata"
    if profile.measurement_unit and profile.availability_evidence == "verified_archived_issue_time":
        return "potentially_suitable_for_forecasting_experiments"
    if profile.measurement_unit and profile.date_semantics.strip():
        return "potentially_suitable_for_historical_feature_research"
    if profile.dataset_coverage.strip() and profile.date_semantics.strip():
        return "suitable_for_descriptive_research"
    return "not_suitable_with_current_metadata"


def validate_observation(
    row: Mapping[str, Any], *, expected_market: str | None = None,
    expected_unit: str | None = None,
) -> list[str]:
    """Check a sample while preserving exact labels and timestamp semantics."""
    errors: list[str] = []
    for field in ("observation_date", "market", "commodity"):
        if not str(row.get(field, "")).strip():
            errors.append(f"{field} is required")
    date_value = row.get("observation_date")
    try:
        datetime.fromisoformat(str(date_value))
    except (TypeError, ValueError):
        errors.append("observation_date must be an ISO date or datetime")
    if expected_market is not None and row.get("market") != expected_market:
        errors.append("market identity does not match the requested exact label")
    unit = row.get("unit")
    if expected_unit is not None and unit != expected_unit:
        errors.append("unit is missing or does not match the documented unit")
    published = row.get("published_at")
    if published is not None:
        try:
            parsed = datetime.fromisoformat(str(published).replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                errors.append("published_at must include a timezone")
        except (TypeError, ValueError):
            errors.append("published_at must be an ISO timestamp with timezone or null")
    return errors


def provenance_sha256(payload: bytes | str | Mapping[str, Any]) -> str:
    """Hash the exact bytes/string or canonical JSON representation."""
    if isinstance(payload, bytes):
        raw = payload
    elif isinstance(payload, str):
        raw = payload.encode("utf-8")
    else:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
