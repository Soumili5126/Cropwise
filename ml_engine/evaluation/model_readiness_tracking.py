"""Read-only, exact-series data accumulation and model readiness tracking."""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd

from ml_engine.dataset_preparation.prepare_training_data import build_training_dataset
from ml_engine.dataset_preparation.validate_model_readiness import (
    HISTORICAL_FEATURES, _audit_target_alignment, assign_chronological_splits,
    validate_historical_features,
)
from ml_engine.evaluation.data_refresh_monitoring import read_refresh_history
from ml_engine.models.train_models import MIN_TRAIN_ROWS, MIN_VALIDATION_ROWS, MIN_TEST_ROWS, target_column_for
from ml_engine.prediction.freshness import configured_max_staleness_days
from ml_engine.preprocessing.preprocess_mandi_data import CROPS
from ml_engine.features.engineer_features import FEATURE_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
FEATURES_DIR = PROCESSED_DIR / "features"
TRAINING_DIR = PROCESSED_DIR / "training"
REGISTRY_PATH = PROJECT_ROOT / "ml_engine" / "models" / "model_registry.json"
REPORT_DIR = PROJECT_ROOT / "ml_engine" / "evaluation" / "reports"
CSV_REPORT_PATH = REPORT_DIR / "model_readiness_report.csv"
TEXT_REPORT_PATH = REPORT_DIR / "model_readiness_report.txt"
HISTORY_DIR = REPORT_DIR / "model_readiness_history"
KEYS = ["Commodity", "Market", "Variety"]
HORIZONS = (1, 7)
SPLIT_MINIMUMS = {"train": MIN_TRAIN_ROWS, "validation": MIN_VALIDATION_ROWS, "test": MIN_TEST_ROWS}


class ModelReadinessTrackingError(ValueError):
    """Raised when exact-series readiness inputs are missing or invalid."""


def _read_csv(path: Path, required: set[str], label: str) -> pd.DataFrame:
    if not path.is_file():
        raise ModelReadinessTrackingError(f"Missing {label}: {path}")
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ModelReadinessTrackingError(f"Could not read {label} {path}: {exc}") from exc
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ModelReadinessTrackingError(f"{path.name} is missing columns: {', '.join(missing)}")
    return frame


def _read_registry(path: Path) -> dict[tuple[str, int], tuple[str, list[dict[str, str]]]]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ModelReadinessTrackingError(f"Could not read production model registry {path}: {exc}") from exc
    result = {}
    for entry in payload.get("models", []):
        crop = str(entry.get("crop", entry.get("commodity", ""))).casefold()
        try:
            horizon = int(entry.get("forecast_horizon_days"))
        except (TypeError, ValueError):
            continue
        if crop and horizon in HORIZONS:
            combos = entry.get("eligible_market_variety_combinations", [])
            result[(crop, horizon)] = (str(entry.get("selected_algorithm", "unknown")), combos)
    return result


def _date_string(value: Any) -> str | None:
    return pd.Timestamp(value).strftime("%Y-%m-%d") if pd.notna(value) else None


def _count_feature_missing(group: pd.DataFrame) -> tuple[int, dict[str, int]]:
    selected = [column for column in FEATURE_COLUMNS if column in group.columns]
    missing = group[selected].isna().sum().astype(int).to_dict()
    return int(sum(missing.values())), missing


def _classify(
    *, registered: bool, fresh: bool, observation_count: int,
    split_counts: dict[str, int], integrity_ok: bool,
) -> str:
    if registered:
        return "Already represented in the production model registry"
    if not fresh:
        return "Not eligible – stale data"
    if observation_count < sum(SPLIT_MINIMUMS.values()) or split_counts["train"] < MIN_TRAIN_ROWS:
        return "Not eligible – insufficient observations"
    if any(split_counts[name] < SPLIT_MINIMUMS[name] for name in ("validation", "test")):
        return "Not eligible – insufficient validation or test rows"
    if not integrity_ok:
        # No model experiment should begin if inputs fail the established checks.
        return "Not eligible – insufficient validation or test rows"
    return "Eligible for experimental evaluation"


def build_model_readiness_report(
    *, processed_dir: Path = PROCESSED_DIR,
    features_dir: Path | None = None,
    training_dir: Path | None = None,
    registry_path: Path = REGISTRY_PATH,
    as_of_date: date | None = None,
    freshness_threshold_days: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Calculate accumulation and split readiness for every exact series/horizon."""
    as_of = as_of_date or date.today()
    features_dir = Path(features_dir) if features_dir is not None else Path(processed_dir) / "features"
    training_dir = Path(training_dir) if training_dir is not None else Path(processed_dir) / "training"
    threshold = configured_max_staleness_days() if freshness_threshold_days is None else freshness_threshold_days
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 0:
        raise ModelReadinessTrackingError("freshness_threshold_days must be a non-negative integer.")
    registry = _read_registry(registry_path)
    rows: list[dict[str, Any]] = []
    target_sources: dict[tuple[str, int], pd.DataFrame] = {}
    persisted_target_sources: dict[tuple[str, int], pd.DataFrame | None] = {}
    for crop in CROPS:
        cleaned_path = Path(processed_dir) / f"mandi_prices_{crop}_cleaned.csv"
        cleaned = _read_csv(cleaned_path, {"Arrival_Date", *KEYS, "Modal_Price"}, "cleaned dataset").copy()
        cleaned["Arrival_Date"] = pd.to_datetime(cleaned["Arrival_Date"], errors="coerce").dt.normalize()
        cleaned["Modal_Price"] = pd.to_numeric(cleaned["Modal_Price"], errors="coerce")
        cleaned = cleaned.dropna(subset=["Arrival_Date", *KEYS, "Modal_Price"])
        feature_path = Path(features_dir) / f"mandi_prices_{crop}_features.csv"
        features = _read_csv(feature_path, {
            "Arrival_Date", *KEYS, "Modal_Price", *HISTORICAL_FEATURES,
        }, "feature dataset").copy()
        features["Arrival_Date"] = pd.to_datetime(features["Arrival_Date"], errors="coerce").dt.normalize()
        features["Modal_Price"] = pd.to_numeric(features["Modal_Price"], errors="coerce")
        features = features.dropna(subset=["Arrival_Date", *KEYS, "Modal_Price"])
        for horizon in HORIZONS:
            target_name = target_column_for(horizon)
            training_path = Path(training_dir) / f"{crop}_{horizon}_day_training.csv"
            if training_path.is_file():
                prepared = _read_csv(training_path, {"Arrival_Date", *KEYS, "Modal_Price", target_name}, "prepared training dataset")
                prepared["Arrival_Date"] = pd.to_datetime(prepared["Arrival_Date"], errors="coerce").dt.normalize()
                prepared[target_name] = pd.to_numeric(prepared[target_name], errors="coerce")
                persisted_target_sources[(crop, horizon)] = prepared.dropna(subset=["Arrival_Date", *KEYS, target_name])
            else:
                persisted_target_sources[(crop, horizon)] = None
            # Refreshes update cleaned/features, not the prepared target CSVs.
            # Rebuild in memory with the canonical target-preparation function
            # so readiness reflects currently available exact future dates.
            target_sources[(crop, horizon)], _ = build_training_dataset(features, horizon)

        for (commodity, market, variety), group in features.groupby(KEYS, sort=True, dropna=False):
            group = group.sort_values("Arrival_Date", kind="stable").reset_index(drop=True)
            clean_mask = (
                cleaned["Commodity"].astype("string").eq(str(commodity))
                & cleaned["Market"].astype("string").eq(str(market))
                & cleaned["Variety"].astype("string").eq(str(variety))
            )
            clean_group = cleaned.loc[clean_mask].sort_values("Arrival_Date", kind="stable").reset_index(drop=True)
            base_columns = ["Arrival_Date", *KEYS, "Modal_Price"]
            feature_base = group[base_columns].reset_index(drop=True)
            clean_base = clean_group[base_columns].reset_index(drop=True)
            base_matches = feature_base.equals(clean_base)
            first = clean_group["Arrival_Date"].min()
            latest = clean_group["Arrival_Date"].max()
            days_since = int((pd.Timestamp(as_of) - latest).days)
            fresh = days_since <= threshold
            age = (pd.Timestamp(as_of) - clean_group["Arrival_Date"]).dt.days
            window_counts = {
                days: int(((age >= 0) & (age < days)).sum()) for days in (7, 30, 60, 90)
            }
            missing_total, missing_by_feature = _count_feature_missing(group)
            series_target_counts: dict[int, int] = {}
            for target_horizon in HORIZONS:
                all_targets = target_sources[(crop, target_horizon)]
                exact_mask = (
                    all_targets["Commodity"].astype("string").eq(str(commodity))
                    & all_targets["Market"].astype("string").eq(str(market))
                    & all_targets["Variety"].astype("string").eq(str(variety))
                )
                series_target_counts[target_horizon] = int(exact_mask.sum())
            for horizon in HORIZONS:
                prepared_all = target_sources[(crop, horizon)]
                mask = (
                    prepared_all["Commodity"].astype("string").eq(str(commodity))
                    & prepared_all["Market"].astype("string").eq(str(market))
                    & prepared_all["Variety"].astype("string").eq(str(variety))
                )
                targets = prepared_all.loc[mask].copy().sort_values("Arrival_Date", kind="stable")
                split, split_info = assign_chronological_splits(targets, horizon)
                split_counts = {name: int(split.eq(name).sum()) for name in ("train", "validation", "test")}
                dates = pd.to_datetime(targets["Arrival_Date"], errors="coerce")
                validation_boundary = split_info["validation_boundary"]
                test_boundary = split_info["test_boundary"]
                train_crossings = int((dates.loc[split.eq("train")] + pd.Timedelta(horizon, unit="D") >= validation_boundary).sum()) if pd.notna(validation_boundary) else 0
                validation_crossings = int((dates.loc[split.eq("validation")] + pd.Timedelta(horizon, unit="D") >= test_boundary).sum()) if pd.notna(test_boundary) else 0
                feature_check = validate_historical_features(targets, group)
                history_mismatches = sum(max(0, value) for value in feature_check.values())
                missing_target_features = int(targets[[c for c in FEATURE_COLUMNS if c in targets]].isna().sum().sum())
                entry = registry.get((crop, horizon))
                algorithm, registered_combinations = entry if entry else (None, [])
                registered = any(
                    str(item.get("Market")) == str(market) and str(item.get("Variety")) == str(variety)
                    for item in registered_combinations if isinstance(item, dict)
                )
                # Verify prepared targets against the complete feature history at exact calendar offsets.
                target_mismatches, unverifiable_targets = _audit_target_alignment(
                    targets, target_column_for(horizon), horizon, group,
                )
                target_count_matches = target_mismatches == 0 and unverifiable_targets == 0
                stored = persisted_target_sources[(crop, horizon)]
                if stored is None:
                    persisted_current = False
                    persisted_count = 0
                else:
                    stored_mask = (
                        stored["Commodity"].astype("string").eq(str(commodity))
                        & stored["Market"].astype("string").eq(str(market))
                        & stored["Variety"].astype("string").eq(str(variety))
                    )
                    stored_group = stored.loc[stored_mask].copy()
                    persisted_count = len(stored_group)
                    current_pairs = targets[[*KEYS, "Arrival_Date", target_column_for(horizon)]].copy()
                    stored_pairs = stored_group[[*KEYS, "Arrival_Date", target_column_for(horizon)]].copy()
                    columns_for_compare = [*KEYS, "Arrival_Date", target_column_for(horizon)]
                    current_pairs = current_pairs.sort_values(columns_for_compare, kind="stable").reset_index(drop=True)
                    stored_pairs = stored_pairs.sort_values(columns_for_compare, kind="stable").reset_index(drop=True)
                    persisted_current = current_pairs.equals(stored_pairs)
                integrity_ok = (
                    target_count_matches and train_crossings == 0 and validation_crossings == 0
                    and split_info["same_date_single_split"] and history_mismatches == 0 and base_matches
                )
                status = _classify(
                    registered=registered, fresh=fresh, observation_count=len(clean_group),
                    split_counts=split_counts, integrity_ok=integrity_ok,
                )
                rows.append({
                    "Crop": crop,
                    "Commodity": str(commodity), "Market": str(market), "Variety": str(variety),
                    "Horizon_Days": horizon, "Total_Observations": len(clean_group),
                    "Feature_Base_Data_Matches_Cleaned": bool(base_matches),
                    "First_Observation_Date": _date_string(first),
                    "Latest_Observation_Date": _date_string(latest),
                    "Days_Since_Latest": days_since,
                    "Observations_Last_7_Days": window_counts[7],
                    "Observations_Last_30_Days": window_counts[30],
                    "Observations_Last_60_Days": window_counts[60],
                    "Observations_Last_90_Days": window_counts[90],
                    "Valid_Target_Rows": len(targets),
                    "Valid_1_Day_Targets": series_target_counts[1],
                    "Valid_7_Day_Targets": series_target_counts[7],
                    "Target_Missing_Rows": max(0, len(clean_group) - len(targets)),
                    "Sufficient_Historical_Observations": len(clean_group) >= sum(SPLIT_MINIMUMS.values()),
                    "Train_Rows": split_counts["train"], "Validation_Rows": split_counts["validation"],
                    "Test_Rows": split_counts["test"],
                    "Purged_Train_Rows": int(split_info["purged_train"]),
                    "Purged_Validation_Rows": int(split_info["purged_validation"]),
                    "Train_Start": _date_string(split_info["train"]["start"]),
                    "Train_End": _date_string(split_info["train"]["end"]),
                    "Validation_Start": _date_string(split_info["validation"]["start"]),
                    "Validation_End": _date_string(split_info["validation"]["end"]),
                    "Test_Start": _date_string(split_info["test"]["start"]),
                    "Test_End": _date_string(split_info["test"]["end"]),
                    "Freshness_Status": "fresh" if fresh else "stale",
                    "Freshness_Threshold_Days": threshold,
                    "Unique_Observation_Dates": int(group["Arrival_Date"].nunique()),
                    "Missing_Feature_Values": missing_target_features,
                    "Missing_Feature_Values_All_Observations": missing_total,
                    "Missing_Feature_Values_By_Column": json.dumps(missing_by_feature, sort_keys=True),
                    "Historical_Feature_Mismatches": history_mismatches,
                    "Target_Date_Matches_Feature_History": bool(target_count_matches),
                    "Target_Alignment_Mismatches": target_mismatches,
                    "Unverifiable_Target_Rows": unverifiable_targets,
                    "Persisted_Training_Rows": persisted_count,
                    "Persisted_Training_Data_Current": bool(persisted_current),
                    "Persisted_Training_Row_Difference": int(len(targets) - persisted_count),
                    "Training_Input_Refresh_Required": not persisted_current,
                    "Recommended_Next_Step": (
                        "Already represented in the production registry; freshness and this experiment-readiness result do not assess model quality."
                        if registered else
                        "Regenerate the prepared horizon dataset from current features before running an experiment."
                        if not persisted_current and status == "Eligible for experimental evaluation" else
                        "Continue monitoring; this series does not currently meet the readiness criteria."
                        if status.startswith("Not eligible") else
                        "Candidate for isolated experimental evaluation; perform normal model validation before any promotion."
                    ),
                    "Horizon_Embargo_Passed": train_crossings == 0 and validation_crossings == 0,
                    "Same_Date_Grouping_Passed": bool(split_info["same_date_single_split"]),
                    "Production_Registered": bool(registered), "Production_Algorithm": algorithm if registered else None,
                    "Readiness_Status": status,
                    "Readiness_Integrity_Passed": bool(integrity_ok),
                    "Experiment_Eligible": status == "Eligible for experimental evaluation",
                    "As_Of_Date": as_of.isoformat(),
                })
    result = pd.DataFrame(rows).sort_values(["Crop", "Market", "Variety", "Horizon_Days"], kind="stable").reset_index(drop=True)
    unique = result.drop_duplicates(["Crop", "Market", "Variety"])
    summary = {
        "as_of_date": as_of.isoformat(), "freshness_threshold_days": threshold,
        "minimum_rows_per_split": dict(SPLIT_MINIMUMS),
        "series_count": int(len(unique)), "horizon_records": int(len(result)),
        "fresh_series": int(unique["Freshness_Status"].eq("fresh").sum()),
        "stale_series": int(unique["Freshness_Status"].eq("stale").sum()),
        "eligible_for_experimental_evaluation": int(result["Experiment_Eligible"].sum()),
        "already_in_production_registry": int(result["Production_Registered"].sum()),
        "not_yet_eligible": int((~result["Experiment_Eligible"] & ~result["Production_Registered"]).sum()),
        "persisted_training_rows_current": int(result["Persisted_Training_Data_Current"].sum()),
        "persisted_training_rows_stale_or_missing": int((~result["Persisted_Training_Data_Current"]).sum()),
        "training_input_refresh_required": int(result["Training_Input_Refresh_Required"].sum()),
        "readiness_status_counts": result["Readiness_Status"].value_counts().to_dict(),
        "historical_snapshot_note": "No compatible prior per-series CSV snapshot was available before this report run.",
    }
    return result, summary


def compare_readiness_snapshots(current: pd.DataFrame, previous: pd.DataFrame | None) -> dict[str, Any]:
    """Compare exact crop/market/variety/horizon keys; never infer absent history."""
    if previous is None or previous.empty:
        return {"available": False, "message": "No prior compatible per-series snapshot is available."}
    keys = ["Crop", "Market", "Variety", "Horizon_Days"]
    old = previous.set_index(keys)
    new = current.set_index(keys)
    changes = []
    for key, row in new.iterrows():
        if key not in old.index:
            continue
        old_row = old.loc[key]
        old_status, new_status = str(old_row["Readiness_Status"]), str(row["Readiness_Status"])
        changes.append({
            "Crop": key[0], "Market": key[1], "Variety": key[2], "Horizon_Days": int(key[3]),
            "Previous_Observations": int(old_row["Total_Observations"]),
            "Current_Observations": int(row["Total_Observations"]),
            "Observations_Added": int(row["Total_Observations"] - old_row["Total_Observations"]),
            "Previous_Status": old_status, "Current_Status": new_status,
            "Newly_Eligible": new_status == "Eligible for experimental evaluation" and old_status != new_status,
            "Became_Stale": row["Freshness_Status"] == "stale" and old_row["Freshness_Status"] != "stale",
            "Recovered_From_Stale": row["Freshness_Status"] == "fresh" and old_row["Freshness_Status"] == "stale",
            "Readiness_Unchanged": old_status == new_status,
        })
    return {"available": True, "compared_records": len(changes), "changes": changes}


def render_readiness_report(frame: pd.DataFrame, summary: dict[str, Any], progress: dict[str, Any]) -> str:
    lines = [
        "CROPWISE AUTOMATED DATA COVERAGE & MODEL READINESS",
        f"As of: {summary['as_of_date']}",
        f"Freshness threshold: {summary['freshness_threshold_days']} days",
        f"Minimum chronological rows per train/validation/test partition: {summary['minimum_rows_per_split']}",
        "Exact commodity/market/variety labels are preserved. Horizon target labels use exact +1/+7 calendar-day Modal_Price observations.",
        "Per-series split dates are chronological; each exact observation date stays in one partition and the existing horizon embargo purges boundary crossings.",
        "Readiness is data suitability for an experiment, not evidence of forecast quality or approval for production.",
        "\nSUMMARY",
        f"Exact series: {summary['series_count']}; series-horizon records: {summary['horizon_records']}",
        f"Fresh series: {summary['fresh_series']}; stale series: {summary['stale_series']}",
        f"Eligible for experimental evaluation: {summary['eligible_for_experimental_evaluation']}",
        f"Already represented in production registry: {summary['already_in_production_registry']}",
        f"Not yet eligible and not registered: {summary['not_yet_eligible']}",
        f"Persisted horizon datasets current for exact series: {summary['persisted_training_rows_current']}/{summary['horizon_records']}; stale or missing: {summary['persisted_training_rows_stale_or_missing']}/{summary['horizon_records']}.",
        f"Exact series/horizon rows requiring prepared-training refresh before use: {summary['training_input_refresh_required']}.",
        f"Readiness statuses: {summary['readiness_status_counts']}",
        "\nHISTORICAL PROGRESS",
        progress.get("message", ""),
    ]
    if progress.get("available"):
        items = progress.get("changes", [])
        if not items:
            lines.append("No matching exact-series/horizon keys were available for comparison.")
        for item in items:
            lines.append(
                f"{item['Crop']} / {item['Market']} / {item['Variety']} / {item['Horizon_Days']}-day: "
                f"observations {item['Previous_Observations']} → {item['Current_Observations']} "
                f"({item['Observations_Added']:+d}); status {item['Previous_Status']} → {item['Current_Status']}; "
                f"newly eligible={item['Newly_Eligible']}, became stale={item['Became_Stale']}, "
                f"recovered={item['Recovered_From_Stale']}, unchanged={item['Readiness_Unchanged']}"
            )
    lines.append("\nSERIES / HORIZON DETAILS")
    for _, row in frame.iterrows():
        lines.extend([
            f"{row['Crop'].title()} / {row['Market']} / {row['Variety']} / {row['Horizon_Days']}-day — {row['Readiness_Status']}",
            f"  Observations={row['Total_Observations']} ({row['First_Observation_Date']} to {row['Latest_Observation_Date']}); "
            f"age={row['Days_Since_Latest']}d ({row['Freshness_Status']}); added in 7/30/60/90d="
            f"{row['Observations_Last_7_Days']}/{row['Observations_Last_30_Days']}/{row['Observations_Last_60_Days']}/{row['Observations_Last_90_Days']}.",
            f"  Exact targets={row['Valid_Target_Rows']}; train={row['Train_Rows']} ({row['Train_Start']}..{row['Train_End']}), "
            f"validation={row['Validation_Rows']} ({row['Validation_Start']}..{row['Validation_End']}), "
            f"test={row['Test_Rows']} ({row['Test_Start']}..{row['Test_End']}); "
            f"purged train/validation={row['Purged_Train_Rows']}/{row['Purged_Validation_Rows']}.",
            f"  Exact target availability: 1-day={row['Valid_1_Day_Targets']}, 7-day={row['Valid_7_Day_Targets']}; "
            f"historical observation screen (>=90)={row['Sufficient_Historical_Observations']}.",
            f"  Integrity: targets match={row['Target_Date_Matches_Feature_History']}; embargo={row['Horizon_Embargo_Passed']}; "
            f"same-date grouping={row['Same_Date_Grouping_Passed']}; historical feature mismatches={row['Historical_Feature_Mismatches']}; "
            f"missing feature values in target rows={row['Missing_Feature_Values']}.",
            f"  Saved training target file current={row['Persisted_Training_Data_Current']} "
            f"(saved rows={row['Persisted_Training_Rows']}; current rows={row['Valid_Target_Rows']}).",
            f"  Next step: {row['Recommended_Next_Step']}",
            f"  Production registry: {row['Production_Registered']}" + (f" ({row['Production_Algorithm']})" if row["Production_Registered"] else ""),
        ])
    lines.extend([
        "\nLIMITATIONS",
        summary["historical_snapshot_note"],
        "The prior training-directory readiness text uses a crop-wide split and lacks a compatible dated per-series CSV, so it is not used to claim series-level progress.",
        "Eligible rows remain experimental candidates only. No models were trained or promoted by this report.",
    ])
    return "\n".join(lines) + "\n"


def run_model_readiness_report(
    *, processed_dir: Path = PROCESSED_DIR, features_dir: Path | None = None,
    training_dir: Path | None = None, registry_path: Path = REGISTRY_PATH,
    csv_path: Path = CSV_REPORT_PATH, text_path: Path = TEXT_REPORT_PATH,
    history_dir: Path = HISTORY_DIR, as_of_date: date | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame, summary = build_model_readiness_report(
        processed_dir=processed_dir, features_dir=features_dir, training_dir=training_dir,
        registry_path=registry_path, as_of_date=as_of_date,
    )
    history_dir = Path(history_dir)
    current_day = (as_of_date or date.today()).isoformat()
    history_files = sorted(
        path for path in history_dir.glob("model_readiness_*.csv")
        if path.stem.removeprefix("model_readiness_") < current_day
    ) if history_dir.is_dir() else []
    prior = None
    prior_date = None
    for path in reversed(history_files):
        try:
            candidate = pd.read_csv(path, encoding="utf-8-sig")
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
            continue
        if not candidate.empty:
            prior, prior_date = candidate, path.stem.removeprefix("model_readiness_")
            break
    progress = compare_readiness_snapshots(frame, prior)
    if progress["available"]:
        progress["message"] = f"Compared with the exact-series snapshot dated {prior_date}."
    summary["historical_snapshot_note"] = progress.get("message", "No compatible prior per-series snapshot was available; this is the baseline report.")
    report = render_readiness_report(frame, summary, progress)
    csv_path, text_path = Path(csv_path), Path(text_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.parent.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    text_path.write_text(report, encoding="utf-8")
    snapshot_path = history_dir / f"model_readiness_{current_day}.csv"
    frame.to_csv(snapshot_path, index=False)
    print(report)
    print(f"Saved CSV: {csv_path}\nSaved text: {text_path}\nSaved snapshot: {snapshot_path}")
    return frame, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR)
    parser.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    parser.add_argument("--csv-output", type=Path, default=CSV_REPORT_PATH)
    parser.add_argument("--text-output", type=Path, default=TEXT_REPORT_PATH)
    args = parser.parse_args(argv)
    run_model_readiness_report(
        processed_dir=args.processed_dir, features_dir=args.features_dir,
        training_dir=args.training_dir, registry_path=args.registry,
        csv_path=args.csv_output, text_path=args.text_output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
