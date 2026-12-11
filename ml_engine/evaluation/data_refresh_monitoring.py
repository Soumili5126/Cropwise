"""Read-only refresh history and market freshness reporting."""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

import pandas as pd

from ml_engine.evaluation.apmc_training_eligibility_audit import AFFECTED_SERIES
from ml_engine.models.train_models import MIN_TRAIN_ROWS
from ml_engine.prediction.freshness import configured_max_staleness_days
from ml_engine.preprocessing.preprocess_mandi_data import CROPS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
REPORT_DIR = PROJECT_ROOT / "ml_engine" / "evaluation" / "reports"
CSV_REPORT_PATH = REPORT_DIR / "data_refresh_monitoring_report.csv"
TEXT_REPORT_PATH = REPORT_DIR / "data_refresh_monitoring_report.txt"
HISTORY_FILENAME = "refresh_history.jsonl"
KEYS = ("Commodity", "Market", "Variety")
REQUIRED = {*KEYS, "Arrival_Date", "Modal_Price"}
INSUFFICIENT_HISTORY_OBSERVATIONS = MIN_TRAIN_ROWS


class DataRefreshMonitoringError(ValueError):
    """Raised when monitoring inputs cannot be read safely."""


def redact_secrets(value: Any) -> Any:
    """Redact credential-like values recursively before any report/API output."""
    if isinstance(value, dict):
        return {
            key: ("[REDACTED]" if re.search(r"api.?key|token|password|secret|authorization", str(key), re.I)
                  else redact_secrets(item))
            for key, item in value.items()
            if str(key).casefold() not in {"files_updated", "cleaned_data_source", "source_path", "file_path"}
        }
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    if isinstance(value, str):
        text = value
        text = re.sub(r"(?i)(api[-_]?key|access[-_]?token|refresh[-_]?token|password|secret)(\s*[=:]\s*)[^\s,&;]+",
                      r"\1\2[REDACTED]", text)
        text = re.sub(r"(?i)([?&](?:api[-_]?key|access[-_]?token|token|password|secret)=)[^&\s]+",
                      r"\1[REDACTED]", text)
        text = re.sub(r"(?i)bearer\s+[A-Za-z0-9._~+/-]+=*", "Bearer [REDACTED]", text)
        text = re.sub(
            r"(?<![\w:])/(?:home|tmp|var|mnt|opt|workspace|Users|private)/[^\s,;]+",
            "[PATH]", text,
        )
        return text
    return value


def read_refresh_history(history_path: Path, limit: int | None = None) -> tuple[list[dict[str, Any]], int]:
    """Read valid JSONL records; malformed lines are counted and skipped."""
    path = Path(history_path)
    if not path.exists():
        return [], 0
    records: list[dict[str, Any]] = []
    malformed = 0
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    continue
                if isinstance(record, dict):
                    records.append(redact_secrets(record))
                else:
                    malformed += 1
    except (OSError, UnicodeError) as exc:
        raise DataRefreshMonitoringError(f"Could not read refresh history: {exc}") from exc
    records.sort(key=lambda item: str(item.get("started_at", "")), reverse=True)
    return (records[:limit] if limit is not None else records), malformed


def build_market_freshness(
    processed_dir: Path = PROCESSED_DIR,
    *,
    as_of_date: date | None = None,
    freshness_threshold_days: int | None = None,
    expected_series: tuple[tuple[str, str, str], ...] = AFFECTED_SERIES,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build one exact crop/market/variety row, including known-but-missing series."""
    as_of = as_of_date or date.today()
    threshold = configured_max_staleness_days() if freshness_threshold_days is None else freshness_threshold_days
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 0:
        raise DataRefreshMonitoringError("freshness_threshold_days must be a non-negative integer.")
    root = Path(processed_dir)
    per_crop: dict[str, pd.DataFrame] = {}
    source_warnings: list[str] = []
    keys_seen: set[tuple[str, str, str]] = {
        (str(crop).title(), str(market), str(variety)) for crop, market, variety in expected_series
    }
    registry_path = PROJECT_ROOT / "ml_engine" / "models" / "model_registry.json"
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        for entry in registry.get("models", []):
            commodity = str(entry.get("commodity") or entry.get("crop", "")).title()
            for combination in entry.get("eligible_market_variety_combinations", []):
                if isinstance(combination, dict):
                    keys_seen.add((commodity, str(combination.get("Market", "")), str(combination.get("Variety", ""))))
    except (OSError, UnicodeError, json.JSONDecodeError):
        source_warnings.append("Model registry could not be read to identify known expected series.")
    for crop in CROPS:
        path = root / f"mandi_prices_{crop}_cleaned.csv"
        if not path.is_file():
            source_warnings.append(f"Missing cleaned dataset for {crop}.")
            per_crop[crop] = pd.DataFrame(columns=[*KEYS, "Arrival_Date", "Modal_Price"])
            continue
        try:
            data = pd.read_csv(path, encoding="utf-8-sig")
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            source_warnings.append(f"Could not read cleaned dataset for {crop}: {exc}")
            per_crop[crop] = pd.DataFrame(columns=[*KEYS, "Arrival_Date", "Modal_Price"])
            continue
        missing = sorted(REQUIRED - set(data.columns))
        if missing:
            source_warnings.append(f"Cleaned dataset for {crop} is missing required columns: {', '.join(missing)}")
            per_crop[crop] = pd.DataFrame(columns=[*KEYS, "Arrival_Date", "Modal_Price"])
            continue
        data = data.copy()
        data["Arrival_Date"] = pd.to_datetime(data["Arrival_Date"], errors="coerce").dt.normalize()
        data["Modal_Price"] = pd.to_numeric(data["Modal_Price"], errors="coerce")
        invalid = data.dropna(subset=[*KEYS, "Arrival_Date", "Modal_Price"])
        if len(invalid) != len(data):
            source_warnings.append(f"Cleaned dataset for {crop} contains {len(data) - len(invalid)} invalid monitoring rows.")
        data = invalid
        per_crop[crop] = data
        keys_seen.update(
            (str(row.Commodity), str(row.Market), str(row.Variety))
            for row in data[list(KEYS)].drop_duplicates().itertuples(index=False)
        )

    rows: list[dict[str, Any]] = []
    crop_summary: dict[str, dict[str, Any]] = {}
    as_of_ts = pd.Timestamp(as_of)
    for crop in CROPS:
        data = per_crop[crop]
        crop_rows = data.loc[data["Commodity"].astype("string").str.strip().str.casefold().eq(crop)]
        crop_summary[crop] = {
            "total_observations": int(len(crop_rows)),
            "market_variety_series": int(crop_rows.groupby(["Market", "Variety"], dropna=False).ngroups),
            "latest_observation_date": (
                crop_rows["Arrival_Date"].max().strftime("%Y-%m-%d") if not crop_rows.empty else None
            ),
            "fresh_series": 0,
            "stale_series": 0,
            "missing_series": 0,
            "insufficient_history_series": 0,
        }
    for commodity, market, variety in sorted(keys_seen, key=lambda item: (item[0].casefold(), item[1], item[2])):
        crop = commodity.strip().casefold()
        if crop not in per_crop:
            continue
        data = per_crop[crop]
        series = data.loc[
            data["Commodity"].astype("string").str.strip().eq(commodity)
            & data["Market"].astype("string").eq(market)
            & data["Variety"].astype("string").eq(variety)
        ]
        if series.empty:
            row = {
                "Crop": crop, "Commodity": commodity, "Market": market, "Variety": variety,
                "Total_Observations": 0, "Latest_Observation_Date": None, "Days_Since_Latest": None,
                "Observations_Last_30_Days": 0, "Freshness_Status": "missing",
                "History_Status": "insufficient_history", "Data_Status": "missing",
            }
            crop_summary[crop]["missing_series"] += 1
            crop_summary[crop]["insufficient_history_series"] += 1
        else:
            latest = series["Arrival_Date"].max()
            age_days = int((as_of_ts - latest).days)
            recent_age = (as_of_ts - series["Arrival_Date"]).dt.days
            freshness = "fresh" if 0 <= age_days <= threshold else "stale"
            history_status = "sufficient_history" if len(series) >= INSUFFICIENT_HISTORY_OBSERVATIONS else "insufficient_history"
            data_status = history_status if history_status == "insufficient_history" else freshness
            row = {
                "Crop": crop, "Commodity": commodity, "Market": market, "Variety": variety,
                "Total_Observations": int(len(series)), "Latest_Observation_Date": latest.strftime("%Y-%m-%d"),
                "Days_Since_Latest": age_days,
                "Observations_Last_30_Days": int(((recent_age >= 0) & (recent_age < 30)).sum()),
                "Freshness_Status": freshness, "History_Status": history_status, "Data_Status": data_status,
            }
            crop_summary[crop][f"{freshness}_series"] += 1
            if history_status == "insufficient_history":
                crop_summary[crop]["insufficient_history_series"] += 1
        rows.append(row)
    frame = pd.DataFrame(rows).sort_values(["Crop", "Market", "Variety"], kind="stable").reset_index(drop=True)
    summary = {
        "as_of_date": as_of.isoformat(), "freshness_threshold_days": threshold,
        "insufficient_history_observations": INSUFFICIENT_HISTORY_OBSERVATIONS,
        "crops": crop_summary, "warnings": source_warnings,
    }
    return frame, summary


def build_monitoring_data(
    processed_dir: Path = PROCESSED_DIR,
    *, as_of_date: date | None = None,
    freshness_threshold_days: int | None = None,
    history_limit: int = 50,
) -> dict[str, Any]:
    """Combine refresh attempts and current exact-series freshness for reports/API."""
    history_path = Path(processed_dir) / HISTORY_FILENAME
    history, malformed_lines = read_refresh_history(history_path, limit=history_limit)
    freshness, coverage = build_market_freshness(
        processed_dir, as_of_date=as_of_date,
        freshness_threshold_days=freshness_threshold_days,
    )
    all_history, all_malformed = read_refresh_history(history_path)
    successful = [item for item in all_history if item.get("status") in {"success", "partial_success"}]
    failed = [item for item in all_history if item.get("status") == "failed"]
    return {
        "history": history,
        "latest_refresh": all_history[0] if all_history else None,
        "last_successful_refresh": successful[0] if successful else None,
        "refresh_counts": {
            "total": len(all_history),
            "success": sum(item.get("status") == "success" for item in all_history),
            "partial_success": sum(item.get("status") == "partial_success" for item in all_history),
            "failure": sum(item.get("status") == "failed" for item in all_history),
            "malformed_history_lines": all_malformed,
        },
        "history_malformed_lines": malformed_lines,
        "freshness": freshness,
        "coverage": coverage,
        "recent_refreshes": all_history[:10],
        "failed_refreshes": failed,
        "partial_refreshes": [item for item in all_history if item.get("status") == "partial_success"],
        "warnings": coverage["warnings"],
    }


def _safe_refresh_line(record: dict[str, Any]) -> str:
    crops = record.get("crops") or {}
    crop_stats = ", ".join(
        f"{crop}: fetched={details.get('records_fetched', 'unknown')}, accepted={details.get('records_accepted', 'unknown')}, "
        f"processed={details.get('records_processed', 'unknown')}, added={details.get('records_added', 'unknown')}, "
        f"latest={details.get('latest_observation_date') or 'none'}"
        for crop, details in crops.items() if isinstance(details, dict)
    )
    duration = record.get("duration_seconds")
    duration_text = f"{duration}s" if duration is not None else "unknown"
    feature = record.get("feature_generation") or {}
    training = record.get("training_dataset_preparation") or {}
    failed_combinations = training.get("failed_crop_horizons", [])
    failed_labels = [
        str(item.get("combination", "unknown")) for item in failed_combinations
        if isinstance(item, dict)
    ]
    return (
        f"{record.get('started_at', 'unknown')} | {record.get('status', 'unknown')} | "
        f"fetched={record.get('records_fetched', 'unknown')} accepted={record.get('records_accepted', 'unknown')} "
        f"processed={record.get('records_processed', 'unknown')} added={record.get('records_added', 'unknown')} "
        f"duplicates={record.get('exact_duplicates_removed', 'unknown')} rejected={record.get('records_rejected', 'unknown')} "
        f"duration={duration_text} crops={crop_stats or ','.join(crops)} "
        f"api={record.get('api_collection_status', 'unknown')} "
        f"features={feature.get('status', 'unknown')} ({feature.get('crops_generated', 0)} crops) "
        f"training={training.get('status', 'unknown')} "
        f"csvs={training.get('csvs_regenerated', 0)} targets_added={training.get('target_rows_added', 0)} "
        f"validation_failures={training.get('validation_failures', 0)} "
        f"failed_crop_horizons={','.join(failed_labels) or 'none'}"
    )


def render_monitoring_report(data: dict[str, Any]) -> str:
    lines = [
        "CROPWISE DATA REFRESH MONITORING REPORT",
        f"Report date: {data['coverage']['as_of_date']}",
        f"Market freshness threshold: {data['coverage']['freshness_threshold_days']} days",
        f"Insufficient history threshold: fewer than {data['coverage']['insufficient_history_observations']} observations",
        "Market labels are exact; APMC and non-APMC series remain separate.",
        "", "LATEST REFRESH RESULT",
    ]
    latest = data.get("latest_refresh")
    lines.append(_safe_refresh_line(latest) if latest else "No refresh attempts have been recorded.")
    lines.append("\nLAST SUCCESSFUL REFRESH")
    last_success = data.get("last_successful_refresh")
    lines.append(_safe_refresh_line(last_success) if last_success else "No successful refresh is recorded.")
    lines.extend(["", "RECENT REFRESH HISTORY"])
    lines.extend(_safe_refresh_line(item) for item in data["recent_refreshes"])
    lines.append("Legacy refresh entries without duration, rejected, or processed fields are shown as unknown; the audit does not infer historical values.")
    counts = data["refresh_counts"]
    lines.extend([
        "", "REFRESH TOTALS",
        f"Attempts: {counts['total']}; success: {counts['success']}; partial success: {counts['partial_success']}; failed: {counts['failure']}.",
        f"Malformed JSONL entries skipped: {counts['malformed_history_lines']}.",
        "", "CROP-WISE CURRENT COVERAGE",
    ])
    for crop, values in data["coverage"]["crops"].items():
        lines.append(
            f"{crop.title()}: {values['total_observations']} observations across {values['market_variety_series']} series; "
            f"latest={values['latest_observation_date'] or 'missing'}; fresh={values['fresh_series']}, "
            f"stale={values['stale_series']}, missing={values['missing_series']}, "
            f"insufficient history={values['insufficient_history_series']}"
        )
    lines.extend(["", "MARKET / VARIETY FRESHNESS"])
    for _, row in data["freshness"].iterrows():
        lines.append(
            f"{row['Crop'].title()} / {row['Market']} / {row['Variety']}: "
            f"observations={row['Total_Observations']}, latest={row['Latest_Observation_Date'] or 'none'}, "
            f"age={row['Days_Since_Latest'] if pd.notna(row['Days_Since_Latest']) else 'n/a'}, "
            f"last30={row['Observations_Last_30_Days']}, freshness={row['Freshness_Status']}, "
            f"history={row['History_Status']}, status={row['Data_Status']}"
        )
    lines.extend(["", "FAILED REFRESH ATTEMPTS"])
    failed = data.get("failed_refreshes", [item for item in data["recent_refreshes"] if item.get("status") == "failed"])
    if not failed:
        lines.append("No failed attempts in the recent history window.")
    for item in failed:
        lines.append(f"{item.get('started_at', 'unknown')}: {'; '.join(map(str, item.get('errors', []))) or 'no error detail recorded'}")
    lines.extend(["", "PARTIAL REFRESH ATTEMPTS"])
    partial = data.get("partial_refreshes", [item for item in data["recent_refreshes"] if item.get("status") == "partial_success"])
    if not partial:
        lines.append("No partial refresh attempts recorded.")
    for item in partial:
        details = list(map(str, item.get("errors", []))) + list(map(str, item.get("warnings", [])))
        lines.append(f"{item.get('started_at', 'unknown')}: {'; '.join(details) or 'some crops had no valid observations'}")
    lines.extend(["", "DATA QUALITY WARNINGS"])
    if not data["warnings"]:
        lines.append("No cleaned-dataset coverage warnings.")
    lines.extend(data["warnings"])
    lines.extend([
        "", "RECOMMENDATIONS",
        "Investigate failed and partial refresh entries first; compare API collection, feature generation, and training preparation statuses, then fetch, accepted, rejected, duplicate, and processed counts by crop.",
        "Rejected counts cover unique fetched rows not accepted by scope and preprocessing filters; exact duplicate source rows are counted separately. Processed counts are cleaned aggregate observation keys.",
        "For stale series, confirm the upstream API returned that exact market and variety during recent date windows; do not substitute similarly named APMC labels.",
        "For missing or insufficient-history series, verify market coverage and continue collecting observations before model readiness claims.",
        "This report reads refresh_history.jsonl and current cleaned CSVs only. It does not fetch data or alter datasets.",
    ])
    return "\n".join(lines) + "\n"


def run_report(
    processed_dir: Path = PROCESSED_DIR,
    csv_path: Path = CSV_REPORT_PATH,
    text_path: Path = TEXT_REPORT_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    data = build_monitoring_data(processed_dir)
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    Path(text_path).parent.mkdir(parents=True, exist_ok=True)
    data["freshness"].to_csv(csv_path, index=False)
    Path(text_path).write_text(render_monitoring_report(data), encoding="utf-8")
    print(f"Wrote {len(data['freshness'])} exact market/variety rows to {csv_path}")
    print(f"Saved {text_path}")
    return data["freshness"], data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--csv-output", type=Path, default=CSV_REPORT_PATH)
    parser.add_argument("--text-output", type=Path, default=TEXT_REPORT_PATH)
    args = parser.parse_args(argv)
    run_report(args.processed_dir, args.csv_output, args.text_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
