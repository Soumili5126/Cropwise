"""Evidence-based, read-only research readiness assessments."""
from __future__ import annotations

import json
import math
import csv
from datetime import date
from pathlib import Path
from typing import Any

from django.conf import settings
from django.utils import timezone

from .research_progress import ResearchArtifactError, _read_approved_json
from .serializers import ResearchReadinessSerializer

BASE = "pilots"
PILOTS = {
    "Nadia": {
        "summary": f"{BASE}/nadia_onion/market_intelligence/research_summary.json",
        "qualification": f"{BASE}/nadia_onion/final_qualification_summary.json",
        "descriptive": f"{BASE}/nadia_onion/descriptive_readiness.csv",
        "one_day": f"{BASE}/nadia_onion/horizon_1_day_readiness.csv",
        "seven_day": f"{BASE}/nadia_onion/horizon_7_day_readiness.csv",
        "experiment": f"{BASE}/nadia_onion/experiments/experiment_summary.json",
    },
    "Hooghly": {
        "summary": f"{BASE}/hooghly_onion/pilot_summary.json",
        "qualification": f"{BASE}/hooghly_onion/market_series_qualification_summary.json",
        "experiment": f"{BASE}/hooghly_onion/experiments/rolling_origin/experiment_summary.json",
    },
    "Purba Bardhaman": {
        "summary": f"{BASE}/purba_bardhaman_onion/pilot_summary.json",
        "qualification": f"{BASE}/purba_bardhaman_onion/market_series_qualification_summary.json",
    },
}
REGISTRY = "../../ml_engine/models/model_registry.json"


def _dim(status: str, evidence: list[str], limitations: list[str] | None = None) -> dict[str, Any]:
    return {"status": status, "evidence": evidence[:8], "limitations": (limitations or [])[:8]}


def _read_approved_csv(root: Path, relative_path: str) -> list[dict[str, str]]:
    base = root.resolve()
    path = (base / relative_path).resolve()
    try:
        path.relative_to(base)
    except ValueError as exc:
        raise ResearchArtifactError("Approved CSV path is outside the research root.") from exc
    if path.suffix != ".csv" or not path.is_file() or path.stat().st_size > 2_000_000:
        raise ResearchArtifactError("Approved readiness CSV is unavailable.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _series_index(records: Any, market_field: str, variety_field: str) -> dict[tuple[str, str], dict[str, Any]]:
    if not isinstance(records, list):
        return {}
    result = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        market, variety = record.get(market_field), record.get(variety_field)
        if isinstance(market, str) and isinstance(variety, str) and market and variety:
            result[(market, variety)] = record
    return result


def _metric_rows(experiment: dict[str, Any] | None, district: str) -> dict[tuple[str, str], list[dict[str, Any]]]:
    output: dict[tuple[str, str], list[dict[str, Any]]] = {}
    if not experiment:
        return output
    rows = experiment.get("series_results")
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict) or row.get("district") != district:
                continue
            market, variety, horizon = row.get("market_exact"), row.get("variety_exact"), row.get("horizon_days")
            if not isinstance(market, str) or not isinstance(variety, str) or horizon not in (1, 7):
                continue
            metrics = row.get("aggregate_metrics_same_dates")
            clean = {"horizon_days": horizon, "status": row.get("status")}
            if isinstance(metrics, dict):
                for method in ("persistence", "training_median", "xgboost"):
                    values = metrics.get(method)
                    if isinstance(values, dict):
                        safe = {k: values[k] for k in ("observations", "MAE", "RMSE", "MAPE_percent") if isinstance(values.get(k), (int, float)) and not isinstance(values.get(k), bool) and math.isfinite(values[k])}
                        if safe:
                            clean[method] = safe
            output.setdefault((market, variety), []).append(clean)
    fixed = experiment.get("fixed_series_from_phase_4_9")
    if isinstance(fixed, list):
        for row in fixed:
            if isinstance(row, dict) and isinstance(row.get("market"), str) and isinstance(row.get("variety"), str):
                output.setdefault((row["market"], row["variety"]), []).append({"status": "evaluated"})
    return output


def _district_assessment(root: Path, district: str, today: date, registry_status: str) -> dict[str, Any]:
    src = PILOTS[district]
    summary = _read_approved_json(root, src["summary"])
    if summary.get("district") != district or str(summary.get("crop", "")).casefold() != "onion":
        raise ResearchArtifactError("Readiness source identity mismatch.")
    qualification = _read_approved_json(root, src["qualification"]) if "qualification" in src else None
    experiment = _read_approved_json(root, src["experiment"]) if "experiment" in src else None

    if district == "Nadia":
        latest_value = summary.get("latest_observation_date")
        descriptive = _series_index(_read_approved_csv(root, src["descriptive"]), "market_exact", "variety_exact")
        one_day = _series_index(_read_approved_csv(root, src["one_day"]), "market_exact", "variety_exact")
        seven_day = _series_index(_read_approved_csv(root, src["seven_day"]), "market_exact", "variety_exact")
        qual_series = {key: {"historical": val, "one_day": one_day.get(key), "seven_day": seven_day.get(key)} for key, val in descriptive.items()}
        q_counts = {"one_day": sum(row.get("predictive_experiment_eligible") == "True" for row in one_day.values()),
                    "seven_day": sum(row.get("predictive_experiment_eligible") == "True" for row in seven_day.values())}
        series_reviewed = len(descriptive)
        source_integrity = _dim("requires_more_evidence", [src["summary"], src["qualification"]], ["The qualification audit reports conflicting keys; all ambiguous keys are excluded."])
        historical_count = sum(row.get("descriptive_ready") == "True" for row in descriptive.values())
    else:
        coverage = summary.get("date_coverage", {})
        latest_value = coverage.get("latest") if isinstance(coverage, dict) else None
        if qualification is None or not isinstance(qualification.get("series"), dict):
            raise ResearchArtifactError("Per-series qualification records are unavailable.")
        series_data = qualification["series"]
        descriptive = _series_index(series_data.get("descriptive"), "market_exact", "variety_exact")
        one_day = _series_index(series_data.get("one_day"), "market_exact", "variety_exact")
        seven_day = _series_index(series_data.get("seven_day"), "market_exact", "variety_exact")
        qual_series = {key: {"historical": val, "one_day": one_day.get(key), "seven_day": seven_day.get(key)} for key, val in descriptive.items()}
        q_counts = {
            "one_day": sum(record.get("predictive_experiment_eligible") is True for record in one_day.values()),
            "seven_day": sum(record.get("predictive_experiment_eligible") is True for record in seven_day.values()),
        }
        quality = summary.get("quality", {})
        conflicts = quality.get("conflicting_observation_keys") if isinstance(quality, dict) else None
        source_integrity = _dim("data_eligible" if conflicts == 0 else "requires_more_evidence", [src["summary"], src["qualification"]], [] if conflicts == 0 else ["Source conflict variants are preserved and excluded from qualification."])
        historical_count = summary.get("qualification_counts", {}).get("historical_visualization_eligible")

    try:
        latest = date.fromisoformat(latest_value)
        age = (today - latest).days
        freshness = "fresh" if age <= 30 else "stale"
    except (TypeError, ValueError):
        latest, age, freshness = None, None, "unknown"
    retrieval_ref = src["summary"]
    experiment_metrics = _metric_rows(experiment, district)
    series_keys = set(qual_series) | set(experiment_metrics)
    series_results = []
    for market, variety in sorted(series_keys):
        qualification_row = qual_series.get((market, variety), {})
        historical = qualification_row.get("historical")
        one = qualification_row.get("one_day")
        seven = qualification_row.get("seven_day")
        is_historical = bool(historical and str(historical.get("descriptive_ready")).casefold() == "true")
        horizon_eligibility = {}
        for horizon, record in (("1", one), ("7", seven)):
            if record is None:
                horizon_eligibility[horizon] = "not_assessed"
            else:
                horizon_eligibility[horizon] = "eligible" if str(record.get("predictive_experiment_eligible")).casefold() == "true" else "ineligible"
        metrics = experiment_metrics.get((market, variety), [])
        evaluated = any(item.get("status") == "evaluated" for item in metrics)
        stability_status = "requires_more_evidence" if evaluated else "not_assessed"
        series_latest_text = historical.get("latest_observation_date") if historical else None
        try:
            series_age = (today - date.fromisoformat(series_latest_text)).days if series_latest_text else age
            series_freshness = "fresh" if series_age <= 30 else "stale"
        except (TypeError, ValueError):
            series_age, series_freshness = age, freshness
        limits = []
        if not qualification_row:
            limits.append("Exact-series qualification evidence is unavailable.")
        if series_freshness != "fresh":
            limits.append("Source series freshness is not current under the 30-day assessment screen.")
        if district == "Hooghly" and evaluated:
            limits.append("Rolling-origin aggregate evidence exists, but the retained summary does not contain per-series metrics.")
        if not evaluated:
            limits.append("No exact-series out-of-sample metrics are available in the connected experiment summary.")
        series_results.append({
            "market": market, "variety": variety, "data_freshness": series_freshness,
            "data_quality": "acceptable_with_flags" if historical else "requires_review",
            "historical_coverage": _dim("data_eligible" if is_historical else "requires_more_evidence", [src.get("qualification", src["summary"])], [] if is_historical else ["Historical visualization eligibility was not established in the connected series record."]),
            "reporting_continuity": _dim("data_eligible" if is_historical else "requires_more_evidence", [src.get("descriptive", src.get("qualification", src["summary"]))], ([f"Largest observed reporting gap: {historical.get('largest_gap_days_between_observations')} days."] if historical and historical.get("largest_gap_days_between_observations") is not None else [])),
            "forecasting_research_eligibility": horizon_eligibility,
            "out_of_sample_evaluation": _dim("experiment_completed" if evaluated else "not_assessed", [src.get("experiment", "") ] if evaluated else [], [] if evaluated else ["No experiment result is available for this exact series."]),
            "performance_stability": _dim(stability_status, [src.get("experiment", "")] if evaluated else [], ["Stability is not established from a single experiment summary."] if evaluated else ["No out-of-sample result to assess."]),
            "production_integration": _dim("research_only", ["ml_engine/models/model_registry.json", "backend/predictions/monitoring.py"], ["No exact district/market/variety production integration evidence; research pilots are not registered."]),
            "evaluation_metrics": metrics[:2],
            "evidence_references": [ref for ref in (retrieval_ref, src.get("descriptive"), src.get("qualification"), src.get("one_day"), src.get("seven_day"), src.get("experiment")) if ref],
            "limitations": limits[:8],
        })

    registry_evidence = "ml_engine/models/model_registry.json"
    monitoring_evidence = "backend/predictions/monitoring.py"
    dimensions = {
        "data_provenance_integrity": source_integrity,
        "historical_coverage": _dim("data_eligible" if historical_count else "requires_more_evidence", [src.get("descriptive", src.get("qualification", src["summary"]))], ["Historical eligibility screens do not establish forecasting skill."]),
        "current_freshness": _dim("data_eligible" if freshness == "fresh" else "requires_more_evidence", [src["summary"]], [f"Latest observation: {latest.isoformat() if latest else 'unknown'}; age: {age if age is not None else 'unknown'} days."]),
        "reporting_continuity": _dim("data_eligible" if historical_count else "requires_more_evidence", [src.get("descriptive", src.get("qualification", src["summary"]))], ["Continuity is assessed per exact series and remains separate from freshness."]),
        "forecasting_research_eligibility": _dim("data_eligible" if q_counts.get("one_day") or q_counts.get("seven_day") else "not_assessed", [ref for ref in (src.get("one_day", src.get("qualification")), src.get("seven_day")) if ref], ["Eligibility is a screening result, not proven performance."]),
        "out_of_sample_evaluation": _dim("experiment_completed" if experiment else "not_assessed", [src.get("experiment", "")] if experiment else [], ["Evaluation design differs across district experiments."] if experiment else ["No controlled forecasting experiment has been run."]),
        "performance_stability": _dim("requires_more_evidence" if experiment else "not_assessed", [src.get("experiment", "")] if experiment else [], ["Evidence is limited to existing historical experiments; independent prospective replication is absent."]),
        "production_integration": _dim("research_only", [registry_evidence, monitoring_evidence], [f"Registry status: {registry_status}. No research pilot is identified as production-integrated."]),
    }
    status = "experiment_completed" if experiment else ("data_eligible" if historical_count else "research_only")
    limitations = ["This assessment is evidence triage, not model approval or production readiness.", "No research result changes the production registry or prediction API."]
    if district == "Nadia":
        limitations.append("Full Nadia exact-series qualification records are unavailable in the connected summary artifacts.")
    return {"district": district, "crop": "Onion", "assessment_status": status, "dimensions": dimensions,
            "series": series_results, "evidence_references": [ref for ref in (src["summary"], src.get("qualification"), src.get("experiment"), registry_evidence, monitoring_evidence) if ref], "limitations": limitations}


def build_research_readiness(*, project_root: Path | None = None, today: date | None = None) -> dict[str, Any]:
    project_root = Path(project_root or settings.PROJECT_ROOT).resolve()
    research_root = project_root / "research" / "west_bengal"
    today = today or timezone.localdate()
    registry_path = project_root / "ml_engine" / "models" / "model_registry.json"
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        registry_status = str(registry.get("registry_status", "unknown"))[:120] if isinstance(registry, dict) else "unknown"
    except (OSError, UnicodeError, json.JSONDecodeError):
        registry_status = "unavailable"
    districts = []
    for name in PILOTS:
        try:
            districts.append(_district_assessment(research_root, name, today, registry_status))
        except (ResearchArtifactError, OSError, TypeError, ValueError):
            districts.append({"district": name, "crop": "Onion", "assessment_status": "not_assessed",
                "dimensions": {key: _dim("not_assessed", [], ["Approved evidence artifact unavailable or invalid."]) for key in (
                    "data_provenance_integrity", "historical_coverage", "current_freshness", "reporting_continuity", "forecasting_research_eligibility", "out_of_sample_evaluation", "performance_stability", "production_integration")},
                "series": [], "evidence_references": [], "limitations": ["Approved source artifacts are missing or invalid; no readiness claim is made."]})
    payload = {"assessed_at": timezone.now().isoformat(), "classification_criteria": [
        "not_assessed: approved evidence is absent or cannot be validated.",
        "research_only: research artifacts exist but are not production-integrated.",
        "data_eligible: the source qualification artifact explicitly passes the relevant screen.",
        "experiment_completed: an approved out-of-sample experiment artifact exists; this is not proof of stable skill.",
        "requires_more_evidence: freshness, continuity, stability, or provenance evidence is insufficient.",
        "ready_for_production_evaluation requires repeated recent out-of-sample evidence, stable performance, data governance, monitoring, and documented operational review; none is inferred from eligibility alone.",
        "production_integrated requires explicit registry and production monitoring evidence for that exact district/market/variety.",
    ], "districts": districts}
    serializer = ResearchReadinessSerializer(data=payload)
    serializer.is_valid(raise_exception=True)
    return serializer.validated_data
