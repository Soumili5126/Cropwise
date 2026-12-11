"""Clean and aggregate the latest raw mandi price CSV for each crop."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from ml_engine.data_collection.atomic_publish import atomic_publish_dataframes
from ml_engine.evaluation.data_quality import build_crop_quality_report

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "datasets" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
CROPS = ("potato", "tomato", "onion")
GROUP_KEYS = ["Arrival_Date", "Market", "Commodity", "Variety"]
PRICE_COLUMNS = ["Min_Price", "Modal_Price", "Max_Price"]
REQUIRED_COLUMNS = [*GROUP_KEYS, *PRICE_COLUMNS, "Grade"]
OUTPUT_COLUMNS = [*GROUP_KEYS, *PRICE_COLUMNS, "Source_Record_Count"]


class PreprocessingError(ValueError):
    """Raised when an input CSV cannot be processed safely."""


@dataclass
class CropResult:
    crop: str
    input_path: Path
    output_path: Path
    records_before: int
    records_after: int
    data: pd.DataFrame


def latest_csv(crop: str, raw_dir: Path = RAW_DIR) -> Path | None:
    """Return the most recently modified matching CSV, if one exists."""
    candidates = list(raw_dir.glob(f"mandi_prices_{crop.lower()}_*.csv"))
    return max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name)) if candidates else None


def preprocess_frame(
    frame: pd.DataFrame, source_name: str = "input data", expected_commodity: str | None = None,
) -> tuple[pd.DataFrame, int]:
    """Clean and aggregate source records using the standard modelling rules."""
    frame = frame.copy()
    before = len(frame)
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing_columns:
        raise PreprocessingError(
            f"{source_name} is missing required columns: {', '.join(missing_columns)}"
        )

    frame["Arrival_Date"] = pd.to_datetime(frame["Arrival_Date"], dayfirst=True, errors="coerce")
    for column in PRICE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.dropna(subset=[*GROUP_KEYS, *PRICE_COLUMNS])
    prices = frame[PRICE_COLUMNS].to_numpy(dtype=float)
    valid_prices = (
        np.isfinite(prices).all(axis=1)
        & (prices > 0).all(axis=1)
        & (prices[:, 0] <= prices[:, 1])
        & (prices[:, 1] <= prices[:, 2])
    )
    frame = frame.loc[valid_prices]
    if expected_commodity is not None:
        frame = frame.loc[
            frame["Commodity"].astype("string").str.strip().str.casefold()
            == expected_commodity.strip().casefold()
        ]
    frame = frame.loc[frame["Grade"].astype("string").str.strip().str.upper() == "FAQ"]
    is_onion = frame["Commodity"].astype("string").str.strip().str.lower() == "onion"
    is_red = frame["Variety"].astype("string").str.strip().str.lower() == "red"
    frame = frame.loc[~(is_onion & is_red)]

    aggregated = (
        frame.groupby(GROUP_KEYS, as_index=False, sort=False, dropna=False)
        .agg(**{column: (column, "mean") for column in PRICE_COLUMNS},
             Source_Record_Count=("Arrival_Date", "size"))
    )
    aggregated = aggregated[OUTPUT_COLUMNS].sort_values(
        ["Arrival_Date", "Market", "Commodity", "Variety"], kind="stable"
    ).reset_index(drop=True)
    return aggregated, before


def preprocess_file(input_path: Path, expected_commodity: str | None = None) -> tuple[pd.DataFrame, int]:
    """Load, clean, and aggregate one raw file; return data and source row count."""
    try:
        frame = pd.read_csv(input_path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise PreprocessingError(f"Could not read {input_path}: {exc}") from exc

    return preprocess_frame(frame, str(input_path), expected_commodity=expected_commodity)


def _print_summary(result: CropResult) -> None:
    data = result.data
    if data.empty:
        date_range = "no valid dates"
    else:
        date_range = f"{data['Arrival_Date'].min():%Y-%m-%d} to {data['Arrival_Date'].max():%Y-%m-%d}"
    print(f"\n{result.crop.title()} ({result.input_path.name})")
    print(f"Records before: {result.records_before}; after: {result.records_after}")
    print(f"Date range: {date_range}")
    print(f"Market counts: {data['Market'].value_counts(dropna=False).to_dict()}")
    print(f"Variety counts: {data['Variety'].value_counts(dropna=False).to_dict()}")
    print(f"Missing values: {data.isna().sum().to_dict()}")
    duplicates = int(data.duplicated(GROUP_KEYS).sum())
    print(f"Duplicate keys remaining: {duplicates}")
    print(f"Saved: {result.output_path}")


def preprocess_crop(crop: str, raw_dir: Path = RAW_DIR, output_dir: Path = PROCESSED_DIR) -> CropResult | None:
    """Process the latest CSV for a crop, returning None when the input is absent."""
    normalized = crop.strip().lower()
    if normalized not in CROPS:
        raise ValueError(f"crop must be one of: {', '.join(CROPS)}")
    input_path = latest_csv(normalized, raw_dir)
    if input_path is None:
        warnings.warn(f"No raw CSV found for {normalized} in {raw_dir}; skipping.", RuntimeWarning)
        return None

    try:
        source = pd.read_csv(input_path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise PreprocessingError(f"Could not read {input_path}: {exc}") from exc
    data, before = preprocess_frame(source, str(input_path), expected_commodity=normalized)
    if data.empty:
        raise PreprocessingError(f"No valid {normalized} observations remain; existing processed files were preserved.")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"mandi_prices_{normalized}_cleaned.csv"
    report_path = output_dir / "data_quality" / f"{normalized}_series_quality.csv"
    quality_report = build_crop_quality_report(source, data, normalized)
    try:
        atomic_publish_dataframes({output_path: data, report_path: quality_report})
    except (OSError, ValueError) as exc:
        raise PreprocessingError(f"Could not safely publish {normalized} outputs: {exc}") from exc
    result = CropResult(normalized, input_path, output_path, before, len(data), data)
    _print_summary(result)
    return result


def run_pipeline(raw_dir: Path = RAW_DIR, output_dir: Path = PROCESSED_DIR) -> list[CropResult]:
    """Process every crop that has a readable latest raw CSV."""
    results = []
    for crop in CROPS:
        try:
            result = preprocess_crop(crop, raw_dir, output_dir)
        except PreprocessingError as exc:
            warnings.warn(f"Skipping {crop}: {exc}", RuntimeWarning)
            continue
        if result is not None:
            results.append(result)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args(argv)
    results = run_pipeline(args.raw_dir, args.output_dir)
    if not results:
        print("No crops were processed; check that raw CSV files are present and valid.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
