"""Read-only quality audit for prepared crop training datasets."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any
import warnings

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = PROJECT_ROOT / "datasets" / "processed" / "training"
CROPS = ("potato", "tomato", "onion")
KEY_COLUMNS = ["Arrival_Date", "Commodity", "Market", "Variety"]
IMPORTANT_COLUMNS = [*KEY_COLUMNS, "Min_Price", "Modal_Price", "Max_Price", "Source_Record_Count"]
PRICE_COLUMNS = ["Min_Price", "Modal_Price", "Max_Price"]
SPLIT_FRACTIONS = (0.70, 0.85)


class AuditError(ValueError):
    """Raised when a training CSV cannot be audited."""


def chronological_split(frame: pd.DataFrame, horizon_days: int) -> dict[str, Any]:
    """Recommend date-ordered 70/15/15 splits with a target-horizon embargo.

    All rows for a date stay together. Training (and validation) rows are
    purged when their label date reaches the next split's first date, preventing
    labels from borrowing observations belonging to a later split.
    """
    dates = pd.to_datetime(frame["Arrival_Date"], errors="coerce")
    unique_dates = pd.DatetimeIndex(dates.dropna().drop_duplicates().sort_values())
    count = len(unique_dates)
    train_cut = int(count * SPLIT_FRACTIONS[0])
    validation_cut = int(count * SPLIT_FRACTIONS[1])
    train_dates = unique_dates[:train_cut]
    validation_dates = unique_dates[train_cut:validation_cut]
    test_dates = unique_dates[validation_cut:]
    validation_start = validation_dates.min() if len(validation_dates) else pd.NaT
    test_start = test_dates.min() if len(test_dates) else pd.NaT

    valid_dates = dates.notna()
    train_mask = valid_dates & dates.isin(train_dates)
    validation_mask = valid_dates & dates.isin(validation_dates)
    test_mask = valid_dates & dates.isin(test_dates)
    original_train_count = int(train_mask.sum())
    original_validation_count = int(validation_mask.sum())
    if pd.notna(validation_start):
        train_mask &= dates + pd.Timedelta(horizon_days, unit="D") < validation_start
    if pd.notna(test_start):
        validation_mask &= dates + pd.Timedelta(horizon_days, unit="D") < test_start

    def segment(mask: pd.Series) -> dict[str, Any]:
        selected = dates.loc[mask]
        return {
            "rows": int(mask.sum()),
            "start": selected.min() if not selected.empty else pd.NaT,
            "end": selected.max() if not selected.empty else pd.NaT,
        }

    return {
        "train": segment(train_mask),
        "validation": segment(validation_mask),
        "test": segment(test_mask),
        "train_purged_for_horizon": original_train_count - int(train_mask.sum()),
        "validation_purged_for_horizon": original_validation_count - int(validation_mask.sum()),
        "validation_boundary": validation_start,
        "test_boundary": test_start,
        "chronological": (
            not (pd.notna(validation_start) and len(train_dates) and train_dates.max() >= validation_start)
            and not (pd.notna(test_start) and len(validation_dates) and validation_dates.max() >= test_start)
        ),
    }


def _date_text(value: Any) -> str:
    return value.strftime("%Y-%m-%d") if pd.notna(value) else "none"


def _numeric_report(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    numeric = pd.to_numeric(frame[column], errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        stats = {"minimum": "n/a", "maximum": "n/a", "mean": "n/a", "median": "n/a", "std": "n/a"}
        extreme_count = 0
    else:
        q1, q3 = valid.quantile([0.25, 0.75])
        iqr = q3 - q1
        extreme_count = int(((valid < q1 - 1.5 * iqr) | (valid > q3 + 1.5 * iqr)).sum())
        stats = {
            "minimum": float(valid.min()), "maximum": float(valid.max()),
            "mean": float(valid.mean()), "median": float(valid.median()),
            "std": float(valid.std()),
        }
    return {
        "nonnumeric": int(numeric.isna().sum()),
        "nonpositive": int((numeric.notna() & (numeric <= 0)).sum()),
        "extreme_iqr": extreme_count,
        "stats": stats,
    }


def audit_dataframe(frame: pd.DataFrame, crop: str, horizon_days: int) -> tuple[dict[str, Any], str]:
    """Inspect a dataset and return structured findings plus a readable report."""
    if horizon_days not in (1, 7):
        raise ValueError("horizon_days must be 1 or 7")
    target = "target_price_1_day" if horizon_days == 1 else "target_price_7_days"
    missing_columns = [column for column in [*IMPORTANT_COLUMNS, target] if column not in frame.columns]
    if missing_columns:
        raise AuditError(f"Missing required columns: {', '.join(missing_columns)}")

    data = frame.copy()
    dates = pd.to_datetime(data["Arrival_Date"], errors="coerce")
    missing_values = {column: int(data[column].isna().sum()) for column in IMPORTANT_COLUMNS + [target]}
    key_dates = dates
    duplicate_count = int(data.assign(Arrival_Date=key_dates).duplicated(KEY_COLUMNS).sum())
    target_quality = _numeric_report(data, target)
    price_quality = {column: _numeric_report(data, column) for column in PRICE_COLUMNS}
    date_values = dates.dropna()
    if date_values.empty:
        coverage = {"start": pd.NaT, "end": pd.NaT, "unique_dates": 0, "invalid_dates": int(dates.isna().sum())}
        splits = {"train": {"rows": 0, "start": pd.NaT, "end": pd.NaT},
                  "validation": {"rows": 0, "start": pd.NaT, "end": pd.NaT},
                  "test": {"rows": 0, "start": pd.NaT, "end": pd.NaT},
                  "train_purged_for_horizon": 0, "validation_purged_for_horizon": 0,
                  "validation_boundary": pd.NaT, "test_boundary": pd.NaT, "chronological": True}
    else:
        data["Arrival_Date"] = dates
        coverage = {
            "start": date_values.min(), "end": date_values.max(),
            "unique_dates": int(date_values.nunique()), "invalid_dates": int(dates.isna().sum()),
        }
        splits = chronological_split(data, horizon_days)

    non_target_input = [column for column in data.columns if column != target]
    leak_tokens = ("target_price", "future", "lead_price", "next_price", "price_after")
    suspicious_inputs = [
        column for column in non_target_input
        if any(token in column.lower() for token in leak_tokens)
    ]
    market_counts = data["Market"].value_counts(dropna=False).to_dict()
    variety_counts = data["Variety"].value_counts(dropna=False).to_dict()
    market_variety_counts = (
        data.groupby(["Market", "Variety"], dropna=False).size().to_dict()
    )
    findings = {
        "crop": crop, "horizon_days": horizon_days, "target": target,
        "rows": len(data), "missing_values": missing_values,
        "duplicate_keys": duplicate_count, "target_quality": target_quality,
        "price_quality": price_quality, "coverage": coverage,
        "market_counts": market_counts, "variety_counts": variety_counts,
        "market_variety_counts": market_variety_counts,
        "suspicious_input_columns": suspicious_inputs, "splits": splits,
    }

    lines = [
        f"{crop.title()} | {horizon_days}-day target ({target})",
        f"Rows: {len(data)}",
        f"Date coverage: {_date_text(coverage['start'])} to {_date_text(coverage['end'])} "
        f"({coverage['unique_dates']} unique dates; {coverage['invalid_dates']} invalid dates)",
        f"Duplicate Arrival_Date/Commodity/Market/Variety keys: {duplicate_count}",
        "Missing important values: " + ", ".join(f"{key}={value}" for key, value in missing_values.items()),
        f"Target numeric failures: {target_quality['nonnumeric']}; nonpositive targets: {target_quality['nonpositive']}",
        "Target statistics: " + ", ".join(f"{key}={value}" for key, value in target_quality["stats"].items()),
        f"Target extreme values by 1.5×IQR rule: {target_quality['extreme_iqr']} (reported only; none removed)",
        "Price quality (nonnumeric / nonpositive / IQR extremes): " + "; ".join(
            f"{column}={quality['nonnumeric']}/{quality['nonpositive']}/{quality['extreme_iqr']}"
            for column, quality in price_quality.items()
        ),
        "Row counts by market: " + repr(market_counts),
        "Row counts by variety: " + repr(variety_counts),
        "Row counts by market and variety: " + repr(market_variety_counts),
        "Target leakage check: " + (
            f"POTENTIAL LEAKAGE column(s) {suspicious_inputs}" if suspicious_inputs
            else f"no target/future-named columns among inputs; {target} is kept as the separate label"
        ),
        "Chronological split recommendation (70% / 15% / 15% unique dates; same-date rows stay together):",
    ]
    for name in ("train", "validation", "test"):
        split = splits[name]
        lines.append(
            f"  {name.title()}: {_date_text(split['start'])} to {_date_text(split['end'])}; "
            f"{split['rows']} rows"
        )
    lines.append(
        f"  Horizon embargo: purged {splits['train_purged_for_horizon']} training and "
        f"{splits['validation_purged_for_horizon']} validation row(s) whose target date reaches the next split."
    )
    lines.append(f"  Chronological order verified: {'yes' if splits['chronological'] else 'no'}")
    return findings, "\n".join(lines)


def audit_file(path: Path, crop: str, horizon_days: int) -> tuple[dict[str, Any], str]:
    """Read and audit a single training CSV without modifying it."""
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise AuditError(f"Could not read {path}: {exc}") from exc
    return audit_dataframe(frame, crop, horizon_days)


def run_audit(training_dir: Path = TRAINING_DIR, report_path: Path | None = None) -> str:
    """Audit all six expected datasets and write the text report."""
    report_path = report_path or training_dir / "audit_report.txt"
    sections = [
        "CROP PRICE PREDICTION — TRAINING DATA QUALITY AUDIT",
        "Outliers are identified with the 1.5×IQR rule and are never removed.",
        "Input-feature leakage check is column-name based; target columns remain labels.",
        "Split boundaries use unique Arrival_Date values. Horizon embargo prevents a training/validation label from reaching the next split.",
    ]
    audited = 0
    for crop in CROPS:
        for horizon in (1, 7):
            path = training_dir / f"{crop}_{horizon}_day_training.csv"
            if not path.is_file():
                sections.append(f"\n{crop.title()} | {horizon}-day target\nMISSING FILE: {path}")
                warnings.warn(f"Missing training dataset {path}", RuntimeWarning)
                continue
            try:
                _, section = audit_file(path, crop, horizon)
            except AuditError as exc:
                sections.append(f"\n{crop.title()} | {horizon}-day target\nAUDIT ERROR: {exc}")
                continue
            sections.append("\n" + section)
            audited += 1
    sections.append(f"\nDatasets successfully audited: {audited}/6")
    report = "\n".join(sections) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Audit report saved to: {report_path}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    report = run_audit(args.training_dir, args.report)
    return 0 if "Datasets successfully audited: 6/6" in report else 1


if __name__ == "__main__":
    raise SystemExit(main())
