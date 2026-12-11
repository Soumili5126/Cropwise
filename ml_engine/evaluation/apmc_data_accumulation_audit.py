"""Read-only APMC data accumulation and model-readiness audit."""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from ml_engine.dataset_preparation.prepare_training_data import build_training_dataset
from ml_engine.evaluation.apmc_split_strategy_audit import assign_series_splits
from ml_engine.evaluation.apmc_training_eligibility_audit import AFFECTED_SERIES
from ml_engine.models.train_models import MIN_TEST_ROWS, MIN_TRAIN_ROWS, MIN_VALIDATION_ROWS
from ml_engine.prediction.freshness import configured_max_staleness_days

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
REPORT_DIR = PROJECT_ROOT / "ml_engine" / "evaluation" / "reports"
CSV_REPORT_PATH = REPORT_DIR / "apmc_data_accumulation_report.csv"
TEXT_REPORT_PATH = REPORT_DIR / "apmc_data_accumulation_report.txt"
HORIZONS = (1, 7)
KEY_COLUMNS = ("Commodity", "Market", "Variety")
REQUIRED_COLUMNS = {*KEY_COLUMNS, "Arrival_Date", "Modal_Price"}


class AccumulationAuditError(ValueError):
    """Raised when the cleaned input cannot support a trustworthy audit."""


def _read_crop(crop: str, processed_dir: Path) -> tuple[pd.DataFrame, Path]:
    path = Path(processed_dir) / f"mandi_prices_{crop}_cleaned.csv"
    if not path.is_file():
        raise AccumulationAuditError(f"Missing cleaned dataset: {path}")
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise AccumulationAuditError(f"Could not read cleaned dataset {path}: {exc}") from exc
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise AccumulationAuditError(f"{path} is missing required columns: {', '.join(missing)}")
    frame = frame.copy()
    frame["Arrival_Date"] = pd.to_datetime(frame["Arrival_Date"], errors="coerce").dt.normalize()
    frame["Modal_Price"] = pd.to_numeric(frame["Modal_Price"], errors="coerce")
    frame = frame.dropna(subset=[*KEY_COLUMNS, "Arrival_Date", "Modal_Price"])
    duplicate_mask = frame.duplicated([*KEY_COLUMNS, "Arrival_Date"], keep=False)
    if duplicate_mask.any():
        raise AccumulationAuditError(
            f"{path} contains {int(duplicate_mask.sum())} rows with duplicate exact observation keys."
        )
    return frame, path


def _fmt(value: Any) -> str | None:
    return value.strftime("%Y-%m-%d") if pd.notna(value) else None


def build_accumulation_audit(
    *,
    processed_dir: Path = PROCESSED_DIR,
    as_of_date: date | None = None,
    freshness_threshold_days: int | None = None,
    series_combinations: Iterable[tuple[str, str, str]] = AFFECTED_SERIES,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Recompute coverage, exact targets, and embargoed per-series splits."""
    as_of = as_of_date or date.today()
    freshness_days = configured_max_staleness_days() if freshness_threshold_days is None else freshness_threshold_days
    if isinstance(freshness_days, bool) or not isinstance(freshness_days, int) or freshness_days < 0:
        raise AccumulationAuditError("freshness_threshold_days must be a non-negative integer.")

    cache: dict[str, tuple[pd.DataFrame, Path]] = {}
    rows: list[dict[str, Any]] = []
    series_summaries: list[dict[str, Any]] = []
    for crop_value, market, variety in series_combinations:
        crop = str(crop_value).strip().casefold()
        if crop not in {"potato", "tomato", "onion"}:
            raise AccumulationAuditError(f"Unsupported crop {crop_value!r}.")
        if crop not in cache:
            cache[crop] = _read_crop(crop, Path(processed_dir))
        crop_data, source = cache[crop]
        selection = (
            crop_data["Commodity"].astype("string").str.strip().str.casefold().eq(crop)
            & crop_data["Market"].astype("string").eq(market)
            & crop_data["Variety"].astype("string").eq(variety)
        )
        series = crop_data.loc[selection].sort_values("Arrival_Date", kind="stable").copy()
        if series.empty:
            raise AccumulationAuditError(f"No cleaned observations for exact series {crop}/{market}/{variety}.")
        dates = pd.DatetimeIndex(series["Arrival_Date"].drop_duplicates().sort_values())
        latest = dates[-1]
        age_days = int((pd.Timestamp(as_of) - latest).days)
        gaps = dates.to_series().diff().dropna().dt.days
        age = (pd.Timestamp(as_of) - series["Arrival_Date"]).dt.days
        base = {
            "Audit_As_Of_Date": as_of.isoformat(),
            "Crop": crop,
            "Commodity": str(series.iloc[0]["Commodity"]),
            "Market": market,
            "Variety": variety,
            "Raw_Observations": len(series),
            "Unique_Observation_Dates": len(dates),
            "First_Observation_Date": _fmt(dates.min()),
            "Latest_Observation_Date": _fmt(latest),
            "Days_Since_Latest": age_days,
            "Latest_Modal_Price": float(series.loc[series["Arrival_Date"].eq(latest), "Modal_Price"].iloc[-1]),
            "Observations_Last_30_Days": int(((age >= 0) & (age < 30)).sum()),
            "Observations_Last_60_Days": int(((age >= 0) & (age < 60)).sum()),
            "Observations_Last_90_Days": int(((age >= 0) & (age < 90)).sum()),
            "Observation_Gaps_Count": int(gaps.gt(1).sum()),
            "Missing_Calendar_Days_Between_Observations": int((gaps - 1).clip(lower=0).sum()),
            "Maximum_Inter_Observation_Gap_Days": int(gaps.max()) if not gaps.empty else 0,
            "Median_Inter_Observation_Gap_Days": float(gaps.median()) if not gaps.empty else 0.0,
            "Latest_Observation_Gap_Days": int(gaps.iloc[-1]) if not gaps.empty else None,
            "Freshness_Threshold_Days": freshness_days,
            "Freshness_Status": "fresh" if 0 <= age_days <= freshness_days else "stale",
            "Cleaned_Data_Source": str(source),
        }
        series_summaries.append(base)

        for horizon in HORIZONS:
            targets, missing_targets = build_training_dataset(series, horizon)
            labels, split = assign_series_splits(targets, horizon)
            train = split["train"]["rows"]
            validation = split["validation"]["rows"]
            test = split["test"]["rows"]
            train_ok = train >= MIN_TRAIN_ROWS
            validation_ok = validation >= MIN_VALIDATION_ROWS
            test_ok = test >= MIN_TEST_ROWS
            deficits = {
                "Training_Rows_Below_Minimum": max(0, MIN_TRAIN_ROWS - train),
                "Validation_Rows_Below_Minimum": max(0, MIN_VALIDATION_ROWS - validation),
                "Test_Rows_Below_Minimum": max(0, MIN_TEST_ROWS - test),
            }
            row = {
                **base,
                "Horizon_Days": horizon,
                "Exact_Target_Matches": len(targets),
                "Rows_Without_Exact_Target": missing_targets,
                "Target_Eligible_Unique_Dates": int(targets["Arrival_Date"].nunique()),
                "Training_Rows": train,
                "Validation_Rows": validation,
                "Test_Rows": test,
                "Purged_Training_Rows": split["purged_train"],
                "Purged_Validation_Rows": split["purged_validation"],
                "Training_Start": _fmt(split["train"]["start"]),
                "Training_End": _fmt(split["train"]["end"]),
                "Validation_Start": _fmt(split["validation"]["start"]),
                "Validation_End": _fmt(split["validation"]["end"]),
                "Test_Start": _fmt(split["test"]["start"]),
                "Test_End": _fmt(split["test"]["end"]),
                "Horizon_Embargo_Valid": (
                    (pd.isna(split["validation_boundary"]) or train == 0
                     or split["train_target_max"] < split["validation_boundary"])
                    and (pd.isna(split["test_boundary"]) or validation == 0
                         or split["validation_target_max"] < split["test_boundary"])
                ),
                "Training_Minimum_Met": train_ok,
                "Validation_Minimum_Met": validation_ok,
                "Test_Minimum_Met": test_ok,
                "All_Split_Minimums_Met": train_ok and validation_ok and test_ok,
                **deficits,
            }
            failed = []
            if not train_ok:
                failed.append(f"training {train}<{MIN_TRAIN_ROWS}")
            if not validation_ok:
                failed.append(f"validation {validation}<{MIN_VALIDATION_ROWS}")
            if not test_ok:
                failed.append(f"test {test}<{MIN_TEST_ROWS}")
            row["Readiness_Assessment"] = (
                "Meets configured split minimums; still requires further stability validation."
                if not failed else "Not yet eligible: " + ", ".join(failed) + "."
            )
            rows.append(row)

    result = pd.DataFrame(rows).sort_values(
        ["Crop", "Market", "Variety", "Horizon_Days"], kind="stable"
    ).reset_index(drop=True)
    summary = {
        "as_of_date": as_of.isoformat(),
        "freshness_threshold_days": freshness_days,
        "minimum_training_rows": MIN_TRAIN_ROWS,
        "minimum_validation_rows": MIN_VALIDATION_ROWS,
        "minimum_test_rows": MIN_TEST_ROWS,
        "split_strategy": "70%/15%/15% of unique exact-target dates, chronological, horizon embargo applied",
        "series": series_summaries,
        "source_files": sorted({item["Cleaned_Data_Source"] for item in series_summaries}),
    }
    return result, summary


def render_report(frame: pd.DataFrame, summary: dict[str, Any]) -> str:
    lines = [
        "APMC DATA ACCUMULATION AND MODEL READINESS REPORT",
        f"Audit date: {summary['as_of_date']}",
        f"Freshness threshold: {summary['freshness_threshold_days']} days (configured project threshold)",
        f"Split minimums: train={summary['minimum_training_rows']}, validation={summary['minimum_validation_rows']}, test={summary['minimum_test_rows']} rows",
        f"Split strategy: {summary['split_strategy']}.",
        "Only exact cleaned crop/market/variety labels are evaluated. APMC and non-APMC labels remain separate.",
        "Recent-window counts include the audit date and the preceding N-1 calendar days.",
        "Freshness describes recency only; it does not imply model readiness.",
        "No models were trained and no datasets or registry entries were changed.",
        "", "SERIES COVERAGE AND FRESHNESS",
    ]
    for item in summary["series"]:
        lines.extend([
            f"{item['Crop'].title()} / {item['Market']} / {item['Variety']}",
            f"  Observations/dates: {item['Raw_Observations']} / {item['Unique_Observation_Dates']}; "
            f"{item['First_Observation_Date']} through {item['Latest_Observation_Date']}",
            f"  Latest price: ₹{item['Latest_Modal_Price']:,.2f}; age {item['Days_Since_Latest']} days; {item['Freshness_Status']}",
            f"  Observations in last 30/60/90 days: {item['Observations_Last_30_Days']}/"
            f"{item['Observations_Last_60_Days']}/{item['Observations_Last_90_Days']}",
            f"  Gaps: {item['Observation_Gaps_Count']} intervals; {item['Missing_Calendar_Days_Between_Observations']} missing calendar days; "
            f"maximum interval {item['Maximum_Inter_Observation_Gap_Days']} days; latest interval {item['Latest_Observation_Gap_Days']} days",
        ])
    lines.extend(["", "HORIZON TARGET AVAILABILITY AND READINESS"])
    for _, row in frame.iterrows():
        lines.extend([
            f"{row['Crop'].title()} / {row['Market']} / {row['Variety']} / {row['Horizon_Days']}-day",
            f"  Exact target matches: {row['Exact_Target_Matches']} of {row['Raw_Observations']} observations; "
            f"{row['Rows_Without_Exact_Target']} lack the exact future date.",
            f"  Eligible dates/splits after embargo: {row['Target_Eligible_Unique_Dates']} dates; "
            f"train={row['Training_Rows']}, validation={row['Validation_Rows']}, test={row['Test_Rows']} "
            f"(purged {row['Purged_Training_Rows']} train, {row['Purged_Validation_Rows']} validation).",
            f"  Split date ranges: train {row['Training_Start']}–{row['Training_End']}; "
            f"validation {row['Validation_Start']}–{row['Validation_End']}; test {row['Test_Start']}–{row['Test_End']}.",
            f"  Meets minimums: train={row['Training_Minimum_Met']}, validation={row['Validation_Minimum_Met']}, "
            f"test={row['Test_Minimum_Met']}; embargo valid={row['Horizon_Embargo_Valid']}.",
            f"  {row['Readiness_Assessment']}",
        ])
    eligible = frame.loc[frame["All_Split_Minimums_Met"]]
    lines.extend(["", "CLOSEST TO EXPERIMENT ELIGIBILITY"])
    if eligible.empty:
        deficits = frame.assign(
            Total_Row_Deficit=frame[[
                "Training_Rows_Below_Minimum", "Validation_Rows_Below_Minimum", "Test_Rows_Below_Minimum"
            ]].sum(axis=1)
        ).sort_values(["Total_Row_Deficit", "Crop", "Market", "Variety", "Horizon_Days"], kind="stable")
        for _, row in deficits.head(5).iterrows():
            lines.append(
                f"{row['Crop'].title()} / {row['Market']} / {row['Variety']} / {row['Horizon_Days']}-day: "
                f"current split-row shortfall total {row['Total_Row_Deficit']} "
                f"(train {row['Training_Rows_Below_Minimum']}, validation {row['Validation_Rows_Below_Minimum']}, "
                f"test {row['Test_Rows_Below_Minimum']})."
            )
        lines.append("This ranks current row deficits only; new data can shift recalculated split boundaries, so it is not a promise that the same number of new observations will make a series eligible.")
    else:
        lines.extend(
            f"{row['Crop'].title()} / {row['Market']} / {row['Variety']} / {row['Horizon_Days']}-day currently meets row minimums; this is not approval to train or promote a model."
            for _, row in eligible.iterrows()
        )
    lines.extend([
        "", "LIMITATIONS AND RECOMMENDATIONS",
        "Exact 1-day and 7-day targets require an observation on precisely the future calendar date; missing days are not interpolated.",
        "The per-series chronological split can be unstable for short or gappy histories. Meeting row minimums alone does not establish reliable predictive performance.",
        "Continue accumulating observations in each exact APMC series, especially where validation or test counts are below threshold; rerun this audit before any further experiment.",
        "Source cleaned files:",
        *[f"  {path}" for path in summary["source_files"]],
    ])
    return "\n".join(lines) + "\n"


def run_audit(
    *, processed_dir: Path = PROCESSED_DIR,
    csv_path: Path = CSV_REPORT_PATH,
    text_path: Path = TEXT_REPORT_PATH,
    as_of_date: date | None = None,
    freshness_threshold_days: int | None = None,
    series_combinations: Iterable[tuple[str, str, str]] = AFFECTED_SERIES,
) -> pd.DataFrame:
    frame, summary = build_accumulation_audit(
        processed_dir=processed_dir,
        as_of_date=as_of_date,
        freshness_threshold_days=freshness_threshold_days,
        series_combinations=series_combinations,
    )
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    Path(text_path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    Path(text_path).write_text(render_report(frame, summary), encoding="utf-8")
    print(frame[["Crop", "Market", "Variety", "Horizon_Days", "Training_Rows", "Validation_Rows", "Test_Rows", "Freshness_Status", "All_Split_Minimums_Met"]].to_string(index=False))
    print(f"Saved {csv_path}\nSaved {text_path}")
    return frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--csv-output", type=Path, default=CSV_REPORT_PATH)
    parser.add_argument("--text-output", type=Path, default=TEXT_REPORT_PATH)
    parser.add_argument("--as-of-date", type=date.fromisoformat, default=None)
    args = parser.parse_args(argv)
    run_audit(
        processed_dir=args.processed_dir,
        csv_path=args.csv_output,
        text_path=args.text_output,
        as_of_date=args.as_of_date,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
