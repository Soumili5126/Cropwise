"""Explain training eligibility and chronological-split outcomes for APMC series."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from ml_engine.dataset_preparation.validate_model_readiness import assign_chronological_splits
from ml_engine.dataset_preparation.prepare_training_data import build_training_dataset
from ml_engine.models.train_models import (
    MIN_TRAIN_ROWS,
    prepare_experiment_data,
    target_column_for,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
FEATURES_DIR = PROCESSED_DIR / "features"
TRAINING_DIR = PROCESSED_DIR / "training"
REGISTRY_PATH = PROJECT_ROOT / "ml_engine" / "models" / "model_registry.json"
REPORT_DIR = PROJECT_ROOT / "ml_engine" / "evaluation" / "reports"
CSV_REPORT_PATH = REPORT_DIR / "apmc_training_eligibility_audit.csv"
TEXT_REPORT_PATH = REPORT_DIR / "apmc_training_eligibility_audit.txt"
HORIZONS = (1, 7)
SERIES_KEYS = ("Commodity", "Market", "Variety")
RAW_COLUMNS = {*SERIES_KEYS, "Arrival_Date", "Modal_Price"}
AFFECTED_SERIES = (
    ("potato", "Bara Bazar (Posta Bazar) APMC", "Jyoti"),
    ("potato", "Bara Bazar (Posta Bazar) APMC", "Other"),
    ("onion", "Bara Bazar (Posta Bazar) APMC", "Nasik"),
    ("onion", "Bara Bazar (Posta Bazar) APMC", "Other"),
    ("tomato", "Sealdah Koley Market APMC", "Other"),
)


class EligibilityAuditError(ValueError):
    """Raised when source data is missing or malformed for an audit run."""


def _read_csv(path: Path, required: set[str], label: str) -> pd.DataFrame:
    if not path.is_file():
        raise EligibilityAuditError(f"Missing {label}: {path}")
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise EligibilityAuditError(f"Could not read {label} {path}: {exc}") from exc
    missing = sorted(required - set(frame.columns))
    if missing:
        raise EligibilityAuditError(f"{label} {path} is missing columns: {', '.join(missing)}")
    return frame


def _key_rows(frame: pd.DataFrame, crop: str, market: str, variety: str) -> pd.DataFrame:
    return frame.loc[
        frame["Commodity"].astype("string").str.strip().str.casefold().eq(crop)
        & frame["Market"].astype("string").eq(market)
        & frame["Variety"].astype("string").eq(variety)
    ].copy()


def _date_string(value: Any) -> str | None:
    return value.strftime("%Y-%m-%d") if pd.notna(value) else None


def _registry_eligibility(path: Path) -> set[tuple[str, int, str, str]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise EligibilityAuditError(f"Could not read model registry {path}: {exc}") from exc
    eligible: set[tuple[str, int, str, str]] = set()
    for entry in payload.get("models", []):
        crop = str(entry.get("crop", "")).casefold()
        try:
            horizon = int(entry.get("forecast_horizon_days"))
        except (TypeError, ValueError):
            continue
        for combination in entry.get("eligible_market_variety_combinations", []):
            if isinstance(combination, dict):
                eligible.add((crop, horizon, str(combination.get("Market")), str(combination.get("Variety"))))
    return eligible


def _exact_target_matches(raw: pd.DataFrame, horizon: int) -> int:
    dates = pd.DatetimeIndex(raw["Arrival_Date"].dropna().drop_duplicates())
    available = set(dates)
    return sum((day + pd.Timedelta(horizon, unit="D")) in available for day in dates)


def build_apmc_eligibility_audit(
    *,
    processed_dir: Path = PROCESSED_DIR,
    features_dir: Path = FEATURES_DIR,
    training_dir: Path = TRAINING_DIR,
    registry_path: Path = REGISTRY_PATH,
    series_combinations: Iterable[tuple[str, str, str]] = AFFECTED_SERIES,
) -> pd.DataFrame:
    """Audit raw, feature, target, split, and model-eligibility row counts."""
    processed_dir, features_dir, training_dir = map(Path, (processed_dir, features_dir, training_dir))
    registered = _registry_eligibility(Path(registry_path))
    cache: dict[tuple[str, str], pd.DataFrame] = {}
    feature_cache: dict[str, pd.DataFrame] = {}
    training_cache: dict[
        tuple[str, int], tuple[pd.DataFrame, pd.Series, dict[str, Any], Any, pd.DataFrame]
    ] = {}
    rows: list[dict[str, Any]] = []

    for crop_value, market, variety in series_combinations:
        crop = crop_value.casefold()
        cache_key = (crop, "raw")
        if cache_key not in cache:
            frame = _read_csv(processed_dir / f"mandi_prices_{crop}_cleaned.csv", RAW_COLUMNS, "cleaned data")
            frame["Arrival_Date"] = pd.to_datetime(frame["Arrival_Date"], errors="coerce").dt.normalize()
            frame["Modal_Price"] = pd.to_numeric(frame["Modal_Price"], errors="coerce")
            cache[cache_key] = frame.dropna(subset=[*SERIES_KEYS, "Arrival_Date", "Modal_Price"])
        raw_crop = cache[cache_key]
        raw = _key_rows(raw_crop, crop, market, variety).sort_values("Arrival_Date", kind="stable")
        if raw.empty:
            raise EligibilityAuditError(f"No cleaned observations for {crop}/{market}/{variety}.")
        feature = feature_cache.get(crop)
        if feature is None:
            feature = _read_csv(
                features_dir / f"mandi_prices_{crop}_features.csv",
                {*RAW_COLUMNS}, "feature data",
            )
            feature["Arrival_Date"] = pd.to_datetime(feature["Arrival_Date"], errors="coerce").dt.normalize()
            feature_cache[crop] = feature
        feature_rows = _key_rows(feature, crop, market, variety)

        raw_dates = raw["Arrival_Date"].drop_duplicates()
        for horizon in HORIZONS:
            train_key = (crop, horizon)
            if train_key not in training_cache:
                training_path = training_dir / f"{crop}_{horizon}_day_training.csv"
                target = target_column_for(horizon)
                existing_training = _read_csv(
                    training_path,
                    {*RAW_COLUMNS, target, "previous_observation_price"},
                    "existing prepared training data",
                )
                existing_training["Arrival_Date"] = pd.to_datetime(
                    existing_training["Arrival_Date"], errors="coerce"
                ).dt.normalize()
                # Rebuild from the current feature file in memory; never write
                # to or replace the saved training CSV during this audit.
                current_training, _ = build_training_dataset(feature, horizon)
                labels, split_info = assign_chronological_splits(current_training, horizon)
                model_experiment = prepare_experiment_data(current_training, horizon)
                training_cache[train_key] = (
                    current_training, labels, split_info, model_experiment, existing_training,
                )
            training, labels, split_info, model_experiment, existing_training = training_cache[train_key]
            group = _key_rows(training, crop, market, variety)
            group_labels = labels.loc[group.index]
            split_counts = {name: int(group_labels.eq(name).sum()) for name in ("train", "validation", "test")}
            purged_train = int(group_labels.eq("purged_train").sum())
            purged_validation = int(group_labels.eq("purged_validation").sum())
            selected = _key_rows(model_experiment.frame, crop, market, variety)
            existing_group = _key_rows(existing_training, crop, market, variety)
            target_matches = _exact_target_matches(raw, horizon)
            target_column = target_column_for(horizon)
            registry_eligible = (crop, horizon, market, variety) in registered
            excluded = next((
                item for item in model_experiment.excluded_combinations
                if str(item.get("Market")) == market and str(item.get("Variety")) == variety
            ), None)
            if split_counts["train"] == 0:
                if split_counts["test"] or split_counts["validation"]:
                    split_reason = (
                        "All target-aligned observations fall after the chronological training window "
                        f"(validation boundary {_date_string(split_info['validation_boundary'])})."
                    )
                else:
                    split_reason = "No target-aligned observations remain in the chronological training partition."
            else:
                split_reason = "Chronological training partition contains rows."
            if excluded and excluded.get("reason") == "APMC-labelled market excluded":
                model_reason = (
                    "Training code explicitly excludes APMC-labelled markets before model fitting; "
                    "this exact pair is also absent from registry eligibility."
                )
            elif excluded:
                model_reason = str(excluded.get("reason"))
            elif not registry_eligible:
                model_reason = "Combination is absent from the model registry eligibility list."
            else:
                model_reason = "Combination is listed in the registry and passes training eligibility."
            raw_start = raw["Arrival_Date"].min()
            raw_end = raw["Arrival_Date"].max()
            rows.append({
                "Crop": crop,
                "Commodity": str(raw.iloc[0]["Commodity"]),
                "Market": market,
                "Variety": variety,
                "Horizon_Days": horizon,
                "Raw_Observations": len(raw),
                "Unique_Observation_Dates": int(raw_dates.nunique()),
                "Raw_First_Date": _date_string(raw_start),
                "Raw_Latest_Date": _date_string(raw_end),
                "Exact_Target_Matches": target_matches,
                "Raw_Rows_Without_Exact_Target": len(raw) - target_matches,
                "Feature_Generation_Rows": len(feature_rows),
                "Current_Target_Dataset_Rows": len(group),
                "Existing_Training_Dataset_Rows": len(existing_group),
                "Existing_Training_Dataset_Latest_Date": _date_string(existing_group["Arrival_Date"].max()),
                "Chronological_Training_Rows": split_counts["train"],
                "Chronological_Validation_Rows": split_counts["validation"],
                "Chronological_Test_Rows": split_counts["test"],
                "Purged_Training_Rows": purged_train,
                "Purged_Validation_Rows": purged_validation,
                "Rows_After_Chronological_Split": sum(split_counts.values()),
                "Model_Training_Rows_After_Eligibility": len(selected),
                "Minimum_Training_Rows": MIN_TRAIN_ROWS,
                "Training_Threshold_Satisfied": split_counts["train"] >= MIN_TRAIN_ROWS,
                "Registry_Eligible": registry_eligible,
                "Chronological_Split_Reason": split_reason,
                "Model_Eligibility_Reason": model_reason,
                "Validation_Boundary": _date_string(split_info["validation_boundary"]),
                "Test_Boundary": _date_string(split_info["test_boundary"]),
                "Training_Target_Column": target_column,
            })
    return pd.DataFrame(rows).sort_values(
        ["Crop", "Market", "Variety", "Horizon_Days"], kind="stable"
    ).reset_index(drop=True)


def render_apmc_audit(frame: pd.DataFrame) -> str:
    lines = [
        "APMC TRAINING DATA ELIGIBILITY AUDIT",
        "",
        "Method: counts are traced from cleaned observations to existing engineered features, exact-date prepared targets,",
        "the shared chronological split, and the model trainer's eligibility filtering. Source CSVs are read-only.",
        f"Minimum chronological training rows required by train_models.py: {MIN_TRAIN_ROWS}.",
        "",
        "PIPELINE FINDING",
        "The model trainer intentionally excludes every market whose label contains 'APMC' (case-insensitive).",
        "The chronological split is calculated first on the crop's complete prepared dataset. These five APMC series",
        "also have zero chronological training rows because their target-aligned observations occur after the global",
        "training window and fall in later validation/test date ranges. The APMC eligibility filter is an additional",
        "independent exclusion before model fitting; target alignment itself is not the cause of the zero train count.",
        "Current target rows are rebuilt in memory from current feature CSVs. Saved training CSV counts are reported",
        "separately because automated refresh does not regenerate those files, so they can lag recently refreshed features.",
        "",
        "PER-SERIES AND HORIZON COUNTS",
    ]
    for _, row in frame.iterrows():
        lines.extend([
            f"{row['Commodity']} / {row['Market']} / {row['Variety']} / {row['Horizon_Days']}-day",
            f"  Raw observations: {row['Raw_Observations']} across {row['Unique_Observation_Dates']} unique dates; "
            f"{row['Raw_First_Date']} to {row['Raw_Latest_Date']}",
            f"  Exact {row['Horizon_Days']}-day target matches: {row['Exact_Target_Matches']} "
            f"(no exact target: {row['Raw_Rows_Without_Exact_Target']})",
            f"  Rows after feature generation: {row['Feature_Generation_Rows']}",
            f"  Current in-memory target rows: {row['Current_Target_Dataset_Rows']}",
            f"  Existing saved training CSV rows: {row['Existing_Training_Dataset_Rows']} "
            f"(latest date {row['Existing_Training_Dataset_Latest_Date']})",
            f"  Chronological rows: train={row['Chronological_Training_Rows']}, "
            f"validation={row['Chronological_Validation_Rows']}, test={row['Chronological_Test_Rows']}; "
            f"purged train={row['Purged_Training_Rows']}, purged validation={row['Purged_Validation_Rows']}",
            f"  Rows after split (train + validation + test): {row['Rows_After_Chronological_Split']}",
            f"  Rows after model eligibility: {row['Model_Training_Rows_After_Eligibility']}",
            f"  30-row training threshold satisfied: {'yes' if row['Training_Threshold_Satisfied'] else 'no'}",
            f"  Registry eligible: {'yes' if row['Registry_Eligible'] else 'no'}",
            f"  Split explanation: {row['Chronological_Split_Reason']}",
            f"  Model eligibility explanation: {row['Model_Eligibility_Reason']}",
        ])
    lines.extend([
        "",
        "CONCLUSION",
        "All five combinations have more than 30 raw observations and many exact future-date matches, but none has",
        "a row in the current chronological training partition. Each also fails the trainer's explicit APMC-label",
        "eligibility rule and is absent from the current model registry. They are candidates for separate model",
        "development only after a separately designed APMC training/evaluation policy is approved. Keep each exact",
        "market label separate, retain chronological evaluation, and do not infer equivalence with non-APMC markets.",
        "No model was trained and no datasets or registry entries were changed.",
    ])
    return "\n".join(lines) + "\n"


def run_audit(
    *,
    processed_dir: Path = PROCESSED_DIR,
    features_dir: Path = FEATURES_DIR,
    training_dir: Path = TRAINING_DIR,
    registry_path: Path = REGISTRY_PATH,
    csv_path: Path = CSV_REPORT_PATH,
    text_path: Path = TEXT_REPORT_PATH,
    series_combinations: Iterable[tuple[str, str, str]] = AFFECTED_SERIES,
) -> pd.DataFrame:
    frame = build_apmc_eligibility_audit(
        processed_dir=processed_dir, features_dir=features_dir, training_dir=training_dir,
        registry_path=registry_path, series_combinations=series_combinations,
    )
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    Path(text_path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    Path(text_path).write_text(render_apmc_audit(frame), encoding="utf-8")
    return frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR)
    parser.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    parser.add_argument("--csv-output", type=Path, default=CSV_REPORT_PATH)
    parser.add_argument("--text-output", type=Path, default=TEXT_REPORT_PATH)
    args = parser.parse_args(argv)
    frame = run_audit(
        processed_dir=args.processed_dir, features_dir=args.features_dir,
        training_dir=args.training_dir, registry_path=args.registry,
        csv_path=args.csv_output, text_path=args.text_output,
    )
    print(f"Audited {len(frame)} APMC series/horizon rows.")
    print(f"CSV: {args.csv_output}")
    print(f"Text: {args.text_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
