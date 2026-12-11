"""Final read-only validation before chronological crop-price model training."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = PROJECT_ROOT / "datasets" / "processed" / "training"
REPORT_PATH = TRAINING_DIR / "model_readiness_report.txt"
CROPS = ("potato", "tomato", "onion")
HORIZONS = (1, 7)
KEYS = ["Commodity", "Market", "Variety"]
SPLIT_FRACTIONS = (0.70, 0.85)
MIN_TRAIN_OBSERVATIONS = 30
MIN_TEST_OBSERVATIONS = 30
HISTORICAL_FEATURES = {
    "previous_observation_price", "price_7_days_earlier", "price_30_days_earlier",
    "rolling_mean_previous_7_days", "rolling_mean_previous_30_days",
}
REQUIRED_BASE = [
    "Arrival_Date", *KEYS, "Modal_Price", "Min_Price", "Max_Price",
    "Source_Record_Count",
]


def _target_column(horizon: int) -> str:
    return "target_price_1_day" if horizon == 1 else "target_price_7_days"


def assign_chronological_splits(frame: pd.DataFrame, horizon: int) -> tuple[pd.Series, dict[str, Any]]:
    """Assign rows by unique observation date and purge target-horizon overlap."""
    if horizon not in HORIZONS:
        raise ValueError("horizon must be 1 or 7")
    dates = pd.to_datetime(frame["Arrival_Date"], errors="coerce")
    unique_dates = pd.DatetimeIndex(dates.dropna().drop_duplicates().sort_values())
    n_dates = len(unique_dates)
    train_cut = int(n_dates * SPLIT_FRACTIONS[0])
    validation_cut = int(n_dates * SPLIT_FRACTIONS[1])
    train_dates = unique_dates[:train_cut]
    validation_dates = unique_dates[train_cut:validation_cut]
    test_dates = unique_dates[validation_cut:]
    validation_start = validation_dates.min() if len(validation_dates) else pd.NaT
    test_start = test_dates.min() if len(test_dates) else pd.NaT

    split = pd.Series("unassigned", index=frame.index, dtype="object")
    split.loc[dates.isin(train_dates)] = "train"
    split.loc[dates.isin(validation_dates)] = "validation"
    split.loc[dates.isin(test_dates)] = "test"
    train_mask = split.eq("train")
    validation_mask = split.eq("validation")
    train_before = int(train_mask.sum())
    validation_before = int(validation_mask.sum())
    if pd.notna(validation_start):
        split.loc[train_mask & (dates + pd.Timedelta(horizon, unit="D") >= validation_start)] = "purged_train"
    if pd.notna(test_start):
        split.loc[validation_mask & (dates + pd.Timedelta(horizon, unit="D") >= test_start)] = "purged_validation"

    parts: dict[str, Any] = {}
    for name in ("train", "validation", "test"):
        mask = split.eq(name)
        part_dates = dates.loc[mask]
        parts[name] = {
            "rows": int(mask.sum()),
            "start": part_dates.min() if len(part_dates) else pd.NaT,
            "end": part_dates.max() if len(part_dates) else pd.NaT,
        }
    parts.update({
        "validation_boundary": validation_start,
        "test_boundary": test_start,
        "purged_train": train_before - parts["train"]["rows"],
        "purged_validation": validation_before - parts["validation"]["rows"],
        "unique_date_count": n_dates,
        "same_date_single_split": all(
            split.loc[dates.eq(date)].nunique() <= 1 for date in unique_dates
        ),
    })
    return split, parts


def _series_expected_features(group: pd.DataFrame) -> dict[str, np.ndarray]:
    group = group.sort_values("Arrival_Date", kind="stable")
    dates = pd.DatetimeIndex(group["Arrival_Date"])
    prices = pd.to_numeric(group["Modal_Price"], errors="coerce")
    by_date = pd.Series(prices.to_numpy(), index=dates)
    index = by_date.index
    indexed = by_date.to_frame("Modal_Price")
    return {
        "previous_observation_price": by_date.shift(1).to_numpy(),
        "price_7_days_earlier": by_date.reindex(index - pd.Timedelta(7, unit="D")).to_numpy(),
        "price_30_days_earlier": by_date.reindex(index - pd.Timedelta(30, unit="D")).to_numpy(),
        "rolling_mean_previous_7_days": indexed["Modal_Price"].rolling("7D", closed="left", min_periods=1).mean().to_numpy(),
        "rolling_mean_previous_30_days": indexed["Modal_Price"].rolling("30D", closed="left", min_periods=1).mean().to_numpy(),
    }


def validate_historical_features(frame: pd.DataFrame,
                                source_frame: pd.DataFrame | None = None) -> dict[str, int]:
    """Recompute history from full source series and compare at prepared rows."""
    required = {"Arrival_Date", *KEYS, "Modal_Price", *HISTORICAL_FEATURES}
    missing = required - set(frame.columns)
    if missing:
        return {column: -1 for column in HISTORICAL_FEATURES}
    data = frame.copy()
    data["Arrival_Date"] = pd.to_datetime(data["Arrival_Date"], errors="coerce")
    data["Modal_Price"] = pd.to_numeric(data["Modal_Price"], errors="coerce")
    data = data.dropna(subset=["Arrival_Date", *KEYS, "Modal_Price"])
    reference = (source_frame.copy() if source_frame is not None else data.copy())
    reference["Arrival_Date"] = pd.to_datetime(reference["Arrival_Date"], errors="coerce")
    reference["Modal_Price"] = pd.to_numeric(reference["Modal_Price"], errors="coerce")
    reference = reference.dropna(subset=["Arrival_Date", *KEYS, "Modal_Price"])
    if not required.issubset(reference.columns):
        return {column: -1 for column in HISTORICAL_FEATURES}
    errors = {column: 0 for column in HISTORICAL_FEATURES}
    for _, group in data.groupby(KEYS, sort=False, dropna=False):
        group = group.sort_values("Arrival_Date", kind="stable")
        ref_group = reference
        for key in KEYS:
            ref_group = ref_group.loc[ref_group[key].eq(group.iloc[0][key])]
        ref_group = ref_group.sort_values("Arrival_Date", kind="stable")
        expected = _series_expected_features(ref_group)
        ref_dates = pd.DatetimeIndex(ref_group["Arrival_Date"])
        group_dates = pd.DatetimeIndex(group["Arrival_Date"])
        for column, expected_values in expected.items():
            expected_at_rows = pd.Series(expected_values, index=ref_dates).reindex(group_dates).to_numpy(dtype=float)
            actual = pd.to_numeric(group[column], errors="coerce").to_numpy(dtype=float)
            matches = np.isclose(actual, expected_at_rows, rtol=1e-9, atol=1e-9, equal_nan=True)
            errors[column] += int((~matches).sum())
    return errors


def _fmt_date(value: Any) -> str:
    return value.strftime("%Y-%m-%d") if pd.notna(value) else "none"


def _audit_target_alignment(data: pd.DataFrame, target: str, horizon: int,
                            feature_frame: pd.DataFrame | None = None) -> tuple[int, int]:
    """Compare labels to future prices; report labels unverifiable without source rows."""
    source = data if feature_frame is None else feature_frame.copy()
    source_required = {"Arrival_Date", *KEYS, "Modal_Price"}
    if not source_required.issubset(source.columns):
        source = data
    source["Arrival_Date"] = pd.to_datetime(source["Arrival_Date"], errors="coerce")
    source["Modal_Price"] = pd.to_numeric(source["Modal_Price"], errors="coerce")
    source = source.dropna(subset=["Arrival_Date", *KEYS, "Modal_Price"])
    mismatches = 0
    unchecked = 0
    for key, group in data.groupby(KEYS, sort=False, dropna=False):
        source_group = source
        for column, value in zip(KEYS, key):
            source_group = source_group.loc[source_group[column].eq(value)]
        group = group.sort_values("Arrival_Date", kind="stable")
        source_group = source_group.sort_values("Arrival_Date", kind="stable")
        values = pd.Series(
            pd.to_numeric(source_group["Modal_Price"], errors="coerce").to_numpy(),
            index=pd.DatetimeIndex(source_group["Arrival_Date"]),
        )
        # Evaluate each prepared row against the full source series, where
        # available. Without it, the final horizon rows can lack their future
        # observation because those future rows themselves have no label.
        expected_dates = pd.DatetimeIndex(group["Arrival_Date"] + pd.Timedelta(horizon, unit="D"))
        row_expected = values.reindex(expected_dates).to_numpy(dtype=float)
        actual = pd.to_numeric(group[target], errors="coerce").to_numpy(dtype=float)
        verifiable = ~np.isnan(row_expected)
        unchecked += int((~verifiable).sum())
        mismatches += int((~np.isclose(actual[verifiable], row_expected[verifiable],
                                       rtol=1e-9, atol=1e-9, equal_nan=False)).sum())
    return mismatches, unchecked


def _outlier_lines(data: pd.DataFrame, target: str) -> tuple[list[str], dict[str, int]]:
    lines: list[str] = []
    counts: dict[str, int] = {}
    for market, group in data.groupby("Market", dropna=False, sort=True):
        values = pd.to_numeric(group[target], errors="coerce")
        valid = values.dropna()
        if valid.empty:
            continue
        q1, q3 = valid.quantile([0.25, 0.75])
        iqr = q3 - q1
        mask = values.lt(q1 - 1.5 * iqr) | values.gt(q3 + 1.5 * iqr)
        outliers = group.loc[mask].copy()
        counts[str(market)] = len(outliers)
        if outliers.empty:
            lines.append(f"  Market {market}: no IQR outliers")
            continue
        outliers[target] = pd.to_numeric(outliers[target], errors="coerce")
        for _, row in outliers.sort_values(["Arrival_Date", "Variety"], kind="stable").iterrows():
            lines.append(
                f"  Market {market} | {row['Arrival_Date']:%Y-%m-%d} | "
                f"Variety={row['Variety']} | {target}={row[target]:g}"
            )
    return lines, counts


def audit_dataset(frame: pd.DataFrame, crop: str, horizon: int,
                  feature_frame: pd.DataFrame | None = None) -> tuple[dict[str, Any], str]:
    """Run readiness checks on one prepared dataset, without changing the input."""
    target = _target_column(horizon)
    required = [*REQUIRED_BASE, target, *HISTORICAL_FEATURES]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    data = frame.copy()
    data["Arrival_Date"] = pd.to_datetime(data["Arrival_Date"], errors="coerce")
    data["Modal_Price"] = pd.to_numeric(data["Modal_Price"], errors="coerce")
    data[target] = pd.to_numeric(data[target], errors="coerce")
    split, splits = assign_chronological_splits(data, horizon)
    data["_readiness_split"] = split

    date_split_violations = 0
    for _, group in data.groupby("Arrival_Date", dropna=False):
        if group["_readiness_split"].nunique() > 1:
            date_split_violations += 1
    train_mask = data["_readiness_split"].eq("train")
    validation_mask = data["_readiness_split"].eq("validation")
    test_mask = data["_readiness_split"].eq("test")
    train_target_crossings = int((data.loc[train_mask, "Arrival_Date"] + pd.Timedelta(horizon, unit="D")
                                  >= splits["validation_boundary"]).sum()) if pd.notna(splits["validation_boundary"]) else 0
    validation_target_crossings = int((data.loc[validation_mask, "Arrival_Date"] + pd.Timedelta(horizon, unit="D")
                                       >= splits["test_boundary"]).sum()) if pd.notna(splits["test_boundary"]) else 0

    target_mismatches, unverifiable_targets = _audit_target_alignment(data, target, horizon, feature_frame)
    history_errors = validate_historical_features(data, feature_frame)
    reserved_target_columns = [column for column in data.columns if column.startswith("target_price_")]
    suspicious = [
        column for column in data.columns
        if column != target and any(token in column.lower() for token in
                                    ("future", "next_price", "lead_price", "price_after", "target_price_"))
    ]
    input_feature_columns = [
        column for column in data.columns
        if column not in ("_readiness_split", *KEYS, "Arrival_Date", *reserved_target_columns)
    ]
    target_in_inputs = target in input_feature_columns

    combination_counts: dict[str, dict[tuple[Any, Any], int]] = {}
    insufficient: list[str] = []
    for split_name in ("train", "validation", "test"):
        subset = data.loc[data["_readiness_split"].eq(split_name)]
        counts = subset.groupby(["Market", "Variety"], dropna=False).size().to_dict()
        combination_counts[split_name] = counts
        if split_name in ("train", "test"):
            threshold = MIN_TRAIN_OBSERVATIONS if split_name == "train" else MIN_TEST_OBSERVATIONS
            all_combinations = data.groupby(["Market", "Variety"], dropna=False).size().index
            for market, variety in all_combinations:
                count = counts.get((market, variety), 0)
                if count < threshold:
                    insufficient.append(f"{split_name}: {market} / {variety} has {count} (<{threshold})")

    outlier_lines, outlier_counts = _outlier_lines(data, target)
    findings = {
        "crop": crop, "horizon": horizon, "target": target, "rows": len(data), "splits": splits,
        "date_split_violations": date_split_violations,
        "train_target_crossings": train_target_crossings,
        "validation_target_crossings": validation_target_crossings,
        "target_alignment_mismatches": target_mismatches,
        "unverifiable_target_rows": unverifiable_targets,
        "historical_feature_mismatches": history_errors,
        "target_columns": reserved_target_columns,
        "input_feature_columns": input_feature_columns,
        "suspicious_future_columns": suspicious,
        "target_in_inputs": target_in_inputs,
        "combination_counts": combination_counts,
        "insufficient_combinations": insufficient,
        "outlier_counts_by_market": outlier_counts,
        "outlier_count": sum(outlier_counts.values()),
    }
    lines = [
        f"{crop.title()} | {horizon}-day model readiness",
        f"Rows: {len(data)}; unique dates: {splits['unique_date_count']}",
        "Chronological split allocation (by unique date; same date remains together):",
    ]
    for name in ("train", "validation", "test"):
        part = splits[name]
        lines.append(f"  {name.title()}: {_fmt_date(part['start'])} to {_fmt_date(part['end'])} ({part['rows']} rows)")
    lines.extend([
        f"  Boundaries: validation starts {_fmt_date(splits['validation_boundary'])}; test starts {_fmt_date(splits['test_boundary'])}",
        f"  Horizon embargo ({horizon} days): purged {splits['purged_train']} train and {splits['purged_validation']} validation rows",
        f"  Same-date split violations: {date_split_violations}; train target crossings: {train_target_crossings}; validation target crossings: {validation_target_crossings}",
        f"  Split date order valid: {splits['same_date_single_split'] and splits['train']['end'] < splits['validation']['start'] < splits['test']['start'] if all(pd.notna(splits[name]['start']) for name in ('train', 'validation', 'test')) else splits['same_date_single_split']}",
        f"Target alignment mismatches against exact +{horizon}-day Modal_Price: {target_mismatches}; unverifiable rows: {unverifiable_targets}",
        "Historical feature recomputation mismatches (must be zero): " + repr(history_errors),
        f"Target label column: {target}; target columns excluded from inputs: {reserved_target_columns}",
        f"Input feature columns checked: {input_feature_columns}",
        f"Suspicious future/target-named input columns: {suspicious}; target included in inputs: {target_in_inputs}",
        f"Combination screening thresholds: training >= {MIN_TRAIN_OBSERVATIONS}; testing >= {MIN_TEST_OBSERVATIONS}",
        "Market-variety row counts by split:",
    ])
    for split_name, counts in combination_counts.items():
        lines.append(f"  {split_name.title()}:")
        if not counts:
            lines.append("    no observations")
        for (market, variety), count in sorted(counts.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))):
            lines.append(f"    {market} / {variety}: {count}")
    lines.append("Insufficient training/testing combinations:")
    lines.extend(f"  {item}" for item in insufficient) if insufficient else lines.append("  none")
    lines.append(f"IQR outliers by market (target prices, 1.5×IQR; retained): {outlier_counts}")
    lines.append("Extreme observations (date | variety | target price; no records changed):")
    lines.extend(outlier_lines or ["  none"])
    return findings, "\n".join(lines)


def run_readiness_audit(training_dir: Path = TRAINING_DIR,
                        report_path: Path | None = None) -> str:
    """Validate all six files and save a detailed model-readiness report."""
    report_path = report_path or training_dir / "model_readiness_report.txt"
    sections = [
        "CROP PRICE PREDICTION — FINAL MODEL READINESS",
        f"Insufficient-count screen: fewer than {MIN_TRAIN_OBSERVATIONS} train or {MIN_TEST_OBSERVATIONS} test rows per market-variety combination is flagged.",
        "Split proportions use unique dates (70/15/15). Horizon embargo purges any row whose target observation date reaches the next split.",
        "Historical features are recomputed from each commodity-market-variety series. Outliers use per-crop-file, per-market 1.5×IQR thresholds and are retained.",
    ]
    completed = 0
    errors = 0
    insufficient_summary: list[str] = []
    integrity_issues: list[str] = []
    for crop in CROPS:
        for horizon in HORIZONS:
            path = training_dir / f"{crop}_{horizon}_day_training.csv"
            if not path.is_file():
                sections.append(f"\n{crop.title()} | {horizon}-day model readiness\nMISSING FILE: {path}")
                errors += 1
                warnings.warn(f"Missing training dataset {path}", RuntimeWarning)
                continue
            try:
                frame = pd.read_csv(path, encoding="utf-8-sig")
                features_path = training_dir.parent / "features" / f"mandi_prices_{crop}_features.csv"
                source_features = pd.read_csv(features_path, encoding="utf-8-sig") if features_path.is_file() else None
                findings, section = audit_dataset(frame, crop, horizon, source_features)
            except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
                sections.append(f"\n{crop.title()} | {horizon}-day model readiness\nVALIDATION ERROR: {exc}")
                errors += 1
                continue
            sections.append("\n" + section)
            completed += 1
            insufficient_summary.extend(
                f"{crop}_{horizon}_day: {item}" for item in findings["insufficient_combinations"]
            )
            history_bad = any(value != 0 for value in findings["historical_feature_mismatches"].values())
            if (findings["date_split_violations"] or findings["train_target_crossings"]
                    or findings["validation_target_crossings"] or findings["target_alignment_mismatches"]
                    or history_bad or findings["suspicious_future_columns"] or findings["target_in_inputs"]):
                integrity_issues.append(f"{crop}_{horizon}_day has one or more leakage/split validation failures")
    sections.append(f"\nDatasets validated: {completed}/6; errors or missing files: {errors}")
    sections.append("Integrity checks: " + (
        "; ".join(integrity_issues) if integrity_issues else
        "all checked split, target alignment, input-column and historical-feature checks passed"
    ))
    sections.append("Coverage limitations: " + (
        "; ".join(insufficient_summary) if insufficient_summary else
        "all market-variety combinations meet the training and testing observation thresholds"
    ))
    report = "\n".join(sections) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Model readiness report saved to: {report_path}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    report = run_readiness_audit(args.training_dir, args.report)
    return 0 if "Datasets validated: 6/6; errors or missing files: 0" in report else 1


if __name__ == "__main__":
    raise SystemExit(main())
