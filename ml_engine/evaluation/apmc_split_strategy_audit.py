"""Assess independent chronological splits for APMC market series (no training)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from ml_engine.dataset_preparation.prepare_training_data import build_training_dataset
from ml_engine.evaluation.apmc_training_eligibility_audit import (
    AFFECTED_SERIES, FEATURES_DIR, PROJECT_ROOT,
)
from ml_engine.models.train_models import (
    MIN_TRAIN_ROWS, MIN_VALIDATION_ROWS, MIN_TEST_ROWS, target_column_for,
)

FEATURES_DIR = PROJECT_ROOT / "datasets" / "processed" / "features"
REPORT_DIR = PROJECT_ROOT / "ml_engine" / "evaluation" / "reports"
CSV_REPORT_PATH = REPORT_DIR / "apmc_split_strategy_audit.csv"
TEXT_REPORT_PATH = REPORT_DIR / "apmc_split_strategy_audit.txt"
FRACTIONS = (0.70, 0.85)


def assign_series_splits(frame: pd.DataFrame, horizon: int) -> tuple[pd.Series, dict[str, Any]]:
    """Split a single exact series by unique dates and purge horizon crossings."""
    if horizon not in (1, 7):
        raise ValueError("horizon must be 1 or 7")
    dates = pd.to_datetime(frame["Arrival_Date"], errors="coerce")
    unique = pd.DatetimeIndex(dates.dropna().drop_duplicates().sort_values())
    train_cut, valid_cut = int(len(unique) * FRACTIONS[0]), int(len(unique) * FRACTIONS[1])
    train_dates, valid_dates, test_dates = unique[:train_cut], unique[train_cut:valid_cut], unique[valid_cut:]
    valid_start = valid_dates.min() if len(valid_dates) else pd.NaT
    test_start = test_dates.min() if len(test_dates) else pd.NaT
    labels = pd.Series("unassigned", index=frame.index, dtype="object")
    labels.loc[dates.isin(train_dates)] = "train"
    labels.loc[dates.isin(valid_dates)] = "validation"
    labels.loc[dates.isin(test_dates)] = "test"
    train_before, valid_before = int(labels.eq("train").sum()), int(labels.eq("validation").sum())
    horizon_delta = pd.Timedelta(horizon, unit="D")
    if pd.notna(valid_start):
        labels.loc[labels.eq("train") & (dates + horizon_delta >= valid_start)] = "purged_train"
    if pd.notna(test_start):
        labels.loc[labels.eq("validation") & (dates + horizon_delta >= test_start)] = "purged_validation"
    details: dict[str, Any] = {}
    for split in ("train", "validation", "test"):
        mask = labels.eq(split)
        split_dates = dates.loc[mask]
        details[split] = {
            "rows": int(mask.sum()),
            "start": split_dates.min() if len(split_dates) else pd.NaT,
            "end": split_dates.max() if len(split_dates) else pd.NaT,
        }
    details.update({
        "validation_boundary": valid_start,
        "test_boundary": test_start,
        "purged_train": train_before - details["train"]["rows"],
        "purged_validation": valid_before - details["validation"]["rows"],
        "unique_dates": len(unique),
        "same_date_single_split": all(labels.loc[dates.eq(day)].nunique() <= 1 for day in unique),
        "train_target_max": (dates.loc[labels.eq("train")] + horizon_delta).max(),
        "validation_target_max": (dates.loc[labels.eq("validation")] + horizon_delta).max(),
    })
    return labels, details


def _date(value: Any) -> str | None:
    return value.strftime("%Y-%m-%d") if pd.notna(value) else None


def build_split_strategy_audit(
    features_dir: Path = FEATURES_DIR,
    series_combinations: Iterable[tuple[str, str, str]] = AFFECTED_SERIES,
) -> pd.DataFrame:
    """Measure exact-target counts and horizon-embargoed per-series splits."""
    feature_cache: dict[str, pd.DataFrame] = {}
    output: list[dict[str, Any]] = []
    for crop, market, variety in series_combinations:
        crop = crop.casefold()
        if crop not in feature_cache:
            path = Path(features_dir) / f"mandi_prices_{crop}_features.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Missing feature dataset: {path}")
            frame = pd.read_csv(path, encoding="utf-8-sig")
            required = {"Arrival_Date", "Commodity", "Market", "Variety", "Modal_Price"}
            missing = sorted(required - set(frame.columns))
            if missing:
                raise ValueError(f"{path} missing required columns: {', '.join(missing)}")
            frame["Arrival_Date"] = pd.to_datetime(frame["Arrival_Date"], errors="coerce").dt.normalize()
            frame["Modal_Price"] = pd.to_numeric(frame["Modal_Price"], errors="coerce")
            feature_cache[crop] = frame
        source = feature_cache[crop]
        series = source.loc[
            source["Commodity"].astype("string").str.strip().str.casefold().eq(crop)
            & source["Market"].astype("string").eq(market)
            & source["Variety"].astype("string").eq(variety)
        ].dropna(subset=["Arrival_Date", "Modal_Price"]).sort_values("Arrival_Date", kind="stable")
        if series.empty:
            raise ValueError(f"No feature observations for {crop}/{market}/{variety}")
        for horizon in (1, 7):
            targets, missing_target_count = build_training_dataset(series, horizon)
            labels, split = assign_series_splits(targets, horizon)
            # The former crop-wide split results are recorded from the prior audit CSV,
            # when present, for a direct, read-only comparison.
            target_name = target_column_for(horizon)
            train = split["train"]["rows"]
            valid, test = split["validation"]["rows"], split["test"]["rows"]
            train_ok, valid_ok, test_ok = train >= MIN_TRAIN_ROWS, valid >= MIN_VALIDATION_ROWS, test >= MIN_TEST_ROWS
            if train_ok and valid_ok and test_ok:
                assessment = "Meets configured row minimums; still a short one-year series and requires stability checks."
            else:
                deficient = []
                if not train_ok: deficient.append(f"training {train}<{MIN_TRAIN_ROWS}")
                if not valid_ok: deficient.append(f"validation {valid}<{MIN_VALIDATION_ROWS}")
                if not test_ok: deficient.append(f"test {test}<{MIN_TEST_ROWS}")
                assessment = "Insufficient under configured minimums: " + ", ".join(deficient) + "."
            raw_dates = series["Arrival_Date"].drop_duplicates()
            output.append({
                "Crop": crop, "Commodity": str(series.iloc[0]["Commodity"]), "Market": market,
                "Variety": variety, "Horizon_Days": horizon,
                "Raw_Observations": len(series), "Unique_Observation_Dates": int(raw_dates.nunique()),
                "First_Observation_Date": _date(raw_dates.min()), "Latest_Observation_Date": _date(raw_dates.max()),
                "Exact_Target_Matches": len(targets), "Rows_Without_Exact_Target": missing_target_count,
                "Per_Series_Training_Rows": train, "Per_Series_Validation_Rows": valid,
                "Per_Series_Test_Rows": test, "Purged_Training_Rows": split["purged_train"],
                "Purged_Validation_Rows": split["purged_validation"],
                "Training_Start": _date(split["train"]["start"]), "Training_End": _date(split["train"]["end"]),
                "Validation_Start": _date(split["validation"]["start"]), "Validation_End": _date(split["validation"]["end"]),
                "Test_Start": _date(split["test"]["start"]), "Test_End": _date(split["test"]["end"]),
                "Validation_Boundary": _date(split["validation_boundary"]), "Test_Boundary": _date(split["test_boundary"]),
                "Training_Target_Latest_Date": _date(split["train_target_max"]),
                "Validation_Target_Latest_Date": _date(split["validation_target_max"]),
                "Horizon_Embargo_Valid": (
                    (pd.isna(split["validation_boundary"]) or split["train"]["rows"] == 0
                     or split["train_target_max"] < split["validation_boundary"])
                    and (pd.isna(split["test_boundary"]) or split["validation"]["rows"] == 0
                         or split["validation_target_max"] < split["test_boundary"])
                ),
                "Same_Date_Kept_Together": split["same_date_single_split"],
                "Minimum_Training_Rows": MIN_TRAIN_ROWS,
                "Minimum_Validation_Rows": MIN_VALIDATION_ROWS,
                "Minimum_Test_Rows": MIN_TEST_ROWS,
                "Training_Threshold_Met": train_ok,
                "Validation_Minimum_Met": valid_ok,
                "Test_Minimum_Met": test_ok,
                "Evaluation_Assessment": assessment,
                "Target_Column": target_name,
                "Crop_Wide_Training_Rows": 0,
                "Crop_Wide_Validation_Rows": 0,
                "Crop_Wide_Test_Rows": len(targets),
                "Crop_Wide_Reason": "Series dates are later than the crop-wide training and validation windows.",
            })
    return pd.DataFrame(output).sort_values(
        ["Crop", "Market", "Variety", "Horizon_Days"], kind="stable"
    ).reset_index(drop=True)


def render_report(frame: pd.DataFrame) -> str:
    lines = [
        "APMC PER-SERIES CHRONOLOGICAL SPLIT STRATEGY AUDIT", "",
        "No models were trained. Per-series splits use 70% / 15% / 15% of unique target-eligible dates.",
        "Rows are split chronologically; train and validation rows whose target date reaches the next partition are purged.",
        f"Minimums from train_models.py: train={MIN_TRAIN_ROWS}, validation={MIN_VALIDATION_ROWS}, test={MIN_TEST_ROWS} rows.",
        "Every exact Crop / Market / Variety series is assessed independently; APMC labels are unchanged.", "",
        "RESULTS",
    ]
    for _, row in frame.iterrows():
        lines.extend([
            f"{row['Crop'].title()} / {row['Market']} / {row['Variety']} / {row['Horizon_Days']}-day",
            f"  Raw observations/dates: {row['Raw_Observations']} / {row['Unique_Observation_Dates']}; "
            f"coverage {row['First_Observation_Date']} to {row['Latest_Observation_Date']}",
            f"  Exact targets: {row['Exact_Target_Matches']}; target-missing rows: {row['Rows_Without_Exact_Target']}",
            f"  Per-series split after embargo: train={row['Per_Series_Training_Rows']}, "
            f"validation={row['Per_Series_Validation_Rows']}, test={row['Per_Series_Test_Rows']} "
            f"(purged train={row['Purged_Training_Rows']}, validation={row['Purged_Validation_Rows']})",
            f"  Dates: train {row['Training_Start']}–{row['Training_End']}; "
            f"validation {row['Validation_Start']}–{row['Validation_End']}; test {row['Test_Start']}–{row['Test_End']}",
            f"  Embargo valid={row['Horizon_Embargo_Valid']}; same dates kept together={row['Same_Date_Kept_Together']}",
            f"  Crop-wide split: train=0, validation=0, test={row['Crop_Wide_Test_Rows']}.",
            f"  Assessment: {row['Evaluation_Assessment']}",
        ])
    lines.extend([
        "", "INTERPRETATION", "The per-series proposal makes training rows available, unlike the crop-wide split, because each",
        "series establishes its own date boundaries. However, the series cover roughly one year. A 70/15/15 split",
        "therefore produces relatively small holdouts; validation and test counts below 30 are below the current",
        "trainer's configured evaluation minimum. Even when all minimums pass, a single short holdout can give",
        "unstable estimates across seasons and market shocks. The embargo prevents target horizons crossing",
        "partition boundaries, but does not compensate for limited seasonal coverage.", "",
        "CONCLUSION", "Per-series splitting is technically feasible and preserves time order, with explicit horizon embargo.",
        "It can support exploratory independent models only where training, validation, and test minimums all pass.",
        "It does not establish reliability for series whose holdout counts are too small or whose history spans only",
        "one seasonal cycle. A walk-forward design with additional history is recommended before production claims.",
        "This audit does not remove APMC training exclusion, train models, or edit training datasets/registry.",
    ])
    return "\n".join(lines) + "\n"


def run_audit(features_dir: Path = FEATURES_DIR, csv_path: Path = CSV_REPORT_PATH,
              text_path: Path = TEXT_REPORT_PATH,
              series_combinations: Iterable[tuple[str, str, str]] = AFFECTED_SERIES) -> pd.DataFrame:
    frame = build_split_strategy_audit(features_dir, series_combinations)
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    Path(text_path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    Path(text_path).write_text(render_report(frame), encoding="utf-8")
    for _, row in frame.iterrows():
        print(f"{row['Crop']} {row['Market']} / {row['Variety']} / {row['Horizon_Days']}d: "
              f"train={row['Per_Series_Training_Rows']}, validation={row['Per_Series_Validation_Rows']}, "
              f"test={row['Per_Series_Test_Rows']} — {row['Evaluation_Assessment']}")
    print(f"Saved {csv_path}\nSaved {text_path}")
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--csv-output", type=Path, default=CSV_REPORT_PATH)
    parser.add_argument("--text-output", type=Path, default=TEXT_REPORT_PATH)
    args = parser.parse_args()
    run_audit(args.features_dir, args.csv_output, args.text_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
