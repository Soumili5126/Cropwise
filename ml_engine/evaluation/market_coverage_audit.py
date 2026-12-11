"""Read-only coverage audit for cleaned mandi series and registered models."""
from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from ml_engine.dataset_preparation.validate_model_readiness import assign_chronological_splits
from ml_engine.models.train_models import MIN_TRAIN_ROWS
from ml_engine.preprocessing.preprocess_mandi_data import CROPS
from ml_engine.prediction.freshness import configured_max_staleness_days

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
TRAINING_DIR = PROCESSED_DIR / "training"
REGISTRY_PATH = PROJECT_ROOT / "ml_engine" / "models" / "model_registry.json"
REPORT_DIR = PROJECT_ROOT / "ml_engine" / "evaluation" / "reports"
CSV_REPORT_PATH = REPORT_DIR / "market_coverage_audit.csv"
TEXT_REPORT_PATH = REPORT_DIR / "market_coverage_audit.txt"
HORIZONS = (1, 7)
KEYS = ["Commodity", "Market", "Variety"]
REQUIRED_COLUMNS = {*KEYS, "Arrival_Date", "Modal_Price"}
WINDOWS = (30, 90, 180, 365)


class CoverageAuditError(ValueError):
    """Raised when the input data cannot support an accurate coverage report."""


def _read_cleaned(crop: str, processed_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = Path(processed_dir) / f"mandi_prices_{crop}_cleaned.csv"
    if not path.is_file():
        raise CoverageAuditError(f"Missing cleaned dataset: {path}")
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise CoverageAuditError(f"Could not read cleaned dataset {path}: {exc}") from exc
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise CoverageAuditError(f"{path} is missing required columns: {', '.join(missing)}")
    summary = {
        "source": str(path),
        "input_rows": len(frame),
        "invalid_dates": 0,
        "invalid_modal_prices": 0,
        "missing_series_keys": 0,
        "duplicate_keys": 0,
    }
    data = frame.copy()
    data["Arrival_Date"] = pd.to_datetime(data["Arrival_Date"], errors="coerce").dt.normalize()
    data["Modal_Price"] = pd.to_numeric(data["Modal_Price"], errors="coerce")
    summary["invalid_dates"] = int(data["Arrival_Date"].isna().sum())
    summary["invalid_modal_prices"] = int(data["Modal_Price"].isna().sum())
    summary["missing_series_keys"] = int(data[KEYS].isna().any(axis=1).sum())
    valid = data.dropna(subset=[*KEYS, "Arrival_Date", "Modal_Price"]).copy()
    summary["duplicate_keys"] = int(valid.duplicated([*KEYS, "Arrival_Date"], keep=False).sum())
    # Cleaned pipeline output is expected to be unique by key. Fail rather than
    # arbitrarily choose a latest price if that invariant has been broken.
    if summary["duplicate_keys"]:
        raise CoverageAuditError(
            f"{path} has {summary['duplicate_keys']} rows with duplicate observation keys."
        )
    return valid, summary


def _load_registry(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CoverageAuditError(f"Could not read model registry {path}: {exc}") from exc
    entries: dict[tuple[str, int], dict[str, Any]] = {}
    for entry in payload.get("models", []):
        crop = str(entry.get("crop", "")).casefold()
        try:
            horizon = int(entry.get("forecast_horizon_days"))
        except (TypeError, ValueError):
            continue
        if crop and horizon in HORIZONS:
            entries[(crop, horizon)] = entry
    return entries


def _training_counts(
    crop: str, horizon: int, training_dir: Path,
) -> tuple[dict[tuple[str, str, str], int] | None, str | None]:
    path = Path(training_dir) / f"{crop}_{horizon}_day_training.csv"
    if not path.is_file():
        return None, str(path)
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise CoverageAuditError(f"Could not read prepared training dataset {path}: {exc}") from exc
    missing = sorted({*KEYS, "Arrival_Date"} - set(frame.columns))
    if missing:
        raise CoverageAuditError(f"{path} is missing required columns: {', '.join(missing)}")
    frame["Arrival_Date"] = pd.to_datetime(frame["Arrival_Date"], errors="coerce")
    frame = frame.dropna(subset=[*KEYS, "Arrival_Date"])
    if frame.empty:
        return {}, str(path)
    split, _ = assign_chronological_splits(frame, horizon)
    train_rows = frame.loc[split.eq("train")]
    counts = {
        (str(commodity).casefold(), str(market), str(variety)): int(count)
        for (commodity, market, variety), count in train_rows.groupby(KEYS, dropna=False).size().items()
    }
    return counts, str(path)


def build_coverage_audit(
    *,
    as_of_date: date | None = None,
    freshness_threshold_days: int | None = None,
    processed_dir: Path = PROCESSED_DIR,
    training_dir: Path = TRAINING_DIR,
    registry_path: Path = REGISTRY_PATH,
    crops: Iterable[str] = CROPS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build one row per exact crop/market/variety and forecast horizon."""
    as_of = as_of_date or date.today()
    freshness_threshold = (
        configured_max_staleness_days()
        if freshness_threshold_days is None else freshness_threshold_days
    )
    if isinstance(freshness_threshold, bool) or not isinstance(freshness_threshold, int) or freshness_threshold < 0:
        raise CoverageAuditError("freshness_threshold_days must be a non-negative integer.")
    as_of_timestamp = pd.Timestamp(as_of)
    registry = _load_registry(registry_path)
    audit_rows: list[dict[str, Any]] = []
    crop_summaries: dict[str, dict[str, Any]] = {}
    source_summaries: dict[str, dict[str, Any]] = {}
    for crop in crops:
        normalized = str(crop).strip().casefold()
        if normalized not in CROPS:
            raise CoverageAuditError(f"Unsupported crop {crop!r}; expected one of {', '.join(CROPS)}.")
        data, source_summary = _read_cleaned(normalized, Path(processed_dir))
        source_summaries[normalized] = source_summary
        crop_rows: list[dict[str, Any]] = []
        training_data = {
            horizon: _training_counts(normalized, horizon, Path(training_dir))
            for horizon in HORIZONS
        }
        for (commodity, market, variety), group in data.groupby(KEYS, sort=True, dropna=False):
            group = group.sort_values("Arrival_Date", kind="stable")
            latest = group.iloc[-1]
            latest_date = latest["Arrival_Date"]
            days_since = int((as_of_timestamp - latest_date).days)
            age = (as_of_timestamp - group["Arrival_Date"]).dt.days
            window_counts = {
                window: int(((age >= 0) & (age <= window)).sum())
                for window in WINDOWS
            }
            series_key = (str(commodity).casefold(), str(market), str(variety))
            for horizon in HORIZONS:
                entry = registry.get((normalized, horizon))
                eligible = (entry or {}).get("eligible_market_variety_combinations", [])
                registered = bool(entry) and any(
                    isinstance(item, dict)
                    and str(item.get("Market")) == str(market)
                    and str(item.get("Variety")) == str(variety)
                    for item in eligible
                )
                counts, training_path = training_data[horizon]
                train_rows = counts.get(series_key, 0) if counts is not None else None
                sufficient = (train_rows >= MIN_TRAIN_ROWS) if train_rows is not None else None
                algorithm = (entry or {}).get("selected_algorithm")
                artifact = (entry or {}).get("model_artifact_path")
                if registered:
                    model_eligibility_reason = "Exact market and variety are listed by the registry."
                elif "APMC" in str(market).upper():
                    model_eligibility_reason = "APMC-labelled market is not eligible in the current training registry."
                else:
                    model_eligibility_reason = "Exact market and variety are not listed by the registry."
                artifact_status = (
                    "not_registered" if entry is None else
                    "not_required" if str(algorithm).casefold() == "persistence" else
                    "available" if artifact and (PROJECT_ROOT / artifact).is_file() else "missing"
                )
                row = {
                    "Audit_As_Of_Date": as_of.isoformat(),
                    "Commodity": commodity,
                    "Crop": normalized,
                    "Market": market,
                    "Variety": variety,
                    "Forecast_Horizon_Days": horizon,
                    "Total_Observations": len(group),
                    "First_Observation_Date": group["Arrival_Date"].min().strftime("%Y-%m-%d"),
                    "Latest_Observation_Date": latest_date.strftime("%Y-%m-%d"),
                    "Days_Since_Latest": days_since,
                    "Latest_Modal_Price": float(latest["Modal_Price"]),
                    "Observations_Last_30_Days": window_counts[30],
                    "Observations_Last_90_Days": window_counts[90],
                    "Observations_Last_180_Days": window_counts[180],
                    "Observations_Last_365_Days": window_counts[365],
                    "Freshness_Status": "fresh" if days_since <= freshness_threshold else "stale",
                    "Registered_Model": bool(registered),
                    "Registered_Algorithm": algorithm,
                    "Model_Version": (entry or {}).get("model_version"),
                    "Model_Artifact_Path": artifact,
                    "Model_Artifact_Status": artifact_status,
                    "Registry_Eligible": bool(registered),
                    "Model_Eligibility_Reason": model_eligibility_reason,
                    "Supervised_Training_Rows": train_rows,
                    "Minimum_Training_Rows": MIN_TRAIN_ROWS,
                    "Sufficient_Historical_Observations": len(group) >= MIN_TRAIN_ROWS,
                    "Sufficient_Chronological_Training_Observations": sufficient,
                    "Cleaned_Data_Source": source_summary["source"],
                    "Training_Data_Source": training_path,
                }
                audit_rows.append(row)
                crop_rows.append(row)
        unique_series = (
            pd.DataFrame(crop_rows).drop_duplicates(["Commodity", "Market", "Variety"])
            if crop_rows else pd.DataFrame(columns=["Commodity", "Market", "Variety", "Days_Since_Latest"])
        )
        crop_summaries[normalized] = {
            "observations": len(data),
            "series_combinations": int(data.groupby(KEYS, dropna=False).ngroups),
            "markets": int(data["Market"].nunique()),
            "first_date": data["Arrival_Date"].min().strftime("%Y-%m-%d") if not data.empty else None,
            "latest_date": data["Arrival_Date"].max().strftime("%Y-%m-%d") if not data.empty else None,
            "fresh_series": int(unique_series["Days_Since_Latest"].le(freshness_threshold).sum()),
            "stale_series": int(unique_series["Days_Since_Latest"].gt(freshness_threshold).sum()),
        }
    result = pd.DataFrame(audit_rows)
    if not result.empty:
        result = result.sort_values(
            ["Crop", "Market", "Variety", "Forecast_Horizon_Days"], kind="stable"
        ).reset_index(drop=True)
    summary = {
        "as_of_date": as_of.isoformat(),
        "freshness_threshold_days": freshness_threshold,
        "minimum_training_rows": MIN_TRAIN_ROWS,
        "crops": crop_summaries,
        "sources": source_summaries,
    }
    return result, summary


def render_coverage_report(audit: pd.DataFrame, summary: dict[str, Any]) -> str:
    """Render a readable text report from audit rows and their source summary."""
    lines = [
        "CROPWISE MARKET DATA COVERAGE AUDIT",
        f"Audit date: {summary['as_of_date']}",
        f"Freshness threshold: {summary['freshness_threshold_days']} days",
        f"Minimum model training threshold: {summary['minimum_training_rows']} chronological training rows",
        "",
        "OVERALL DATASET SUMMARY",
    ]
    total_observations = sum(item["observations"] for item in summary["crops"].values())
    total_series = sum(item["series_combinations"] for item in summary["crops"].values())
    lines.append(f"Crops audited: {len(summary['crops'])}")
    lines.append(f"Total cleaned observations: {total_observations:,}")
    lines.append(f"Distinct exact crop/market/variety series: {total_series}")
    lines.append("Market labels are matched and reported exactly; APMC and non-APMC series are never combined.")
    for crop, source in summary["sources"].items():
        lines.append(
            f"Input {crop}: {source['input_rows']:,} rows; invalid dates={source['invalid_dates']}; "
            f"invalid modal prices={source['invalid_modal_prices']}; missing series keys={source['missing_series_keys']}; "
            f"duplicate-key rows={source['duplicate_keys']}"
        )
    lines.extend(["", "CROP-WISE COVERAGE"])
    for crop, item in summary["crops"].items():
        lines.append(
            f"{crop.title()}: {item['observations']:,} observations; {item['series_combinations']} series; "
            f"{item['markets']} exact markets; {item['first_date']} to {item['latest_date']}; "
            f"fresh series={item['fresh_series']}; stale series={item['stale_series']}"
        )
    base = audit.drop_duplicates(["Commodity", "Market", "Variety"])
    lines.extend(["", "MARKET-WISE COVERAGE (exact labels)"])
    for market, group in base.groupby("Market", sort=True):
        lines.append(
            f"{market}: {group['Total_Observations'].sum():,} observations across "
            f"{group[['Commodity', 'Variety']].drop_duplicates().shape[0]} crop/variety series; "
            f"latest={group['Latest_Observation_Date'].max()}"
        )
    lines.extend(["", "FRESH VERSUS STALE COMBINATIONS"])
    for _, row in base.sort_values(["Freshness_Status", "Crop", "Market", "Variety"]).iterrows():
        lines.append(
            f"{row['Freshness_Status'].upper()}: {row['Commodity']} | {row['Market']} | {row['Variety']} | "
            f"latest {row['Latest_Observation_Date']} ({row['Days_Since_Latest']} days old), "
            f"30d observations={row['Observations_Last_30_Days']}"
        )
    no_30 = base.loc[base["Observations_Last_30_Days"].eq(0)]
    no_90 = base.loc[base["Observations_Last_90_Days"].eq(0)]
    lines.extend(["", "COMBINATIONS WITHOUT RECENT OBSERVATIONS"])
    if no_30.empty:
        lines.append("All series have at least one observation in the last 30 days.")
    else:
        for _, row in no_30.iterrows():
            lines.append(
                f"No observation in 30d: {row['Commodity']} | {row['Market']} | {row['Variety']} | "
                f"latest {row['Latest_Observation_Date']} ({row['Days_Since_Latest']} days old)"
            )
    if no_90.empty:
        lines.append("All series have at least one observation in the last 90 days.")
    else:
        for _, row in no_90.iterrows():
            lines.append(f"No observation in 90d: {row['Commodity']} | {row['Market']} | {row['Variety']}")
    insufficient = base.loc[
        base["Sufficient_Chronological_Training_Observations"].eq(False)
        | base["Sufficient_Chronological_Training_Observations"].isna()
    ]
    lines.extend(["", "COMBINATIONS WITH INSUFFICIENT MODEL TRAINING DATA"])
    if insufficient.empty:
        lines.append(f"All series meet the {summary['minimum_training_rows']}-row training threshold.")
    else:
        for _, row in insufficient.iterrows():
            count = row["Supervised_Training_Rows"]
            count_text = "unavailable" if pd.isna(count) else str(int(count))
            if not row["Registered_Model"] and "APMC" in str(row["Market"]).upper():
                reason = (
                    f"; raw series has {int(row['Total_Observations'])} observations but its APMC label "
                    "is excluded from the current model training registry"
                )
            else:
                reason = ""
            lines.append(
                f"{row['Commodity']} | {row['Market']} | {row['Variety']}: {count_text} chronological "
                f"training rows; required={summary['minimum_training_rows']}{reason}"
            )
    unregistered = base.loc[~base["Registered_Model"]]
    lines.extend(["", "MODEL COVERAGE"])
    for (crop, horizon), group in audit.groupby(["Crop", "Forecast_Horizon_Days"], sort=True):
        registered = group.loc[group["Registered_Model"]]
        lines.append(
            f"{crop.title()} {horizon}-day: registered exact combinations="
            f"{registered[['Market', 'Variety']].drop_duplicates().to_dict('records')}"
        )
    lines.extend(["", "RECOMMENDATIONS"])
    lines.append("Prioritize refresh and source-coverage investigation for series with no observation in the last 30 days.")
    lines.append("Keep APMC and non-APMC labels separate; assess any label mapping only with independent source evidence.")
    lines.append(
        "Collect more observations where the raw series itself is short; where raw history is ample but supervised "
        "training rows are absent, investigate preparation and registry eligibility before requesting more data."
    )
    if not unregistered.empty:
        labels = [f"{row['Commodity']} / {row['Market']} / {row['Variety']}" for _, row in unregistered.iterrows()]
        lines.append("Review unregistered combinations as separate model-coverage candidates; do not imply they are supported by current models.")
        lines.append(f"Unregistered exact combinations: {'; '.join(labels)}")
    lines.append("Treat freshness and model registration independently: a fresh series may still have no registered prediction model.")
    return "\n".join(lines) + "\n"


def run_audit(
    *,
    as_of_date: date | None = None,
    freshness_threshold_days: int | None = None,
    processed_dir: Path = PROCESSED_DIR,
    training_dir: Path = TRAINING_DIR,
    registry_path: Path = REGISTRY_PATH,
    csv_path: Path = CSV_REPORT_PATH,
    text_path: Path = TEXT_REPORT_PATH,
    crops: Iterable[str] = CROPS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate the CSV and readable report without changing source datasets."""
    frame, summary = build_coverage_audit(
        as_of_date=as_of_date, freshness_threshold_days=freshness_threshold_days,
        processed_dir=processed_dir, training_dir=training_dir,
        registry_path=registry_path, crops=crops,
    )
    report = render_coverage_report(frame, summary)
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    Path(text_path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    Path(text_path).write_text(report, encoding="utf-8")
    return frame, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR)
    parser.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    parser.add_argument("--csv-output", type=Path, default=CSV_REPORT_PATH)
    parser.add_argument("--text-output", type=Path, default=TEXT_REPORT_PATH)
    parser.add_argument("--as-of-date", type=date.fromisoformat, default=date.today())
    parser.add_argument("--freshness-threshold-days", type=int, default=None)
    args = parser.parse_args(argv)
    frame, summary = run_audit(
        as_of_date=args.as_of_date, freshness_threshold_days=args.freshness_threshold_days,
        processed_dir=args.processed_dir,
        training_dir=args.training_dir, registry_path=args.registry,
        csv_path=args.csv_output, text_path=args.text_output,
    )
    print(f"Coverage audit date: {summary['as_of_date']}")
    print(f"Exact crop/market/variety/horizon rows: {len(frame)}")
    print(f"CSV report: {args.csv_output}")
    print(f"Text report: {args.text_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
