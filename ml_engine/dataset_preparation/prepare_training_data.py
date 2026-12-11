"""Create exact-calendar-day future price targets for each crop."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import warnings

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_DIR = PROJECT_ROOT / "datasets" / "processed" / "features"
TRAINING_DIR = PROJECT_ROOT / "datasets" / "processed" / "training"
CROPS = ("potato", "tomato", "onion")
SERIES_KEYS = ["Commodity", "Market", "Variety"]
REQUIRED_COLUMNS = [*SERIES_KEYS, "Arrival_Date", "Modal_Price"]


class TrainingDataError(ValueError):
    """Raised when feature data cannot be used to create targets."""


@dataclass
class TrainingDataResult:
    crop: str
    horizon_days: int
    input_path: Path
    output_path: Path
    rows_before_target_filter: int
    missing_targets: int
    data: pd.DataFrame


def build_training_dataset(features: pd.DataFrame, horizon_days: int) -> tuple[pd.DataFrame, int]:
    """Attach exact-date targets within each commodity/market/variety series.

    Returns the rows with available targets and the number excluded because the
    requested future observation was absent.
    """
    if horizon_days not in (1, 7):
        raise ValueError("horizon_days must be 1 or 7")
    missing = sorted(set(REQUIRED_COLUMNS) - set(features.columns))
    if missing:
        raise TrainingDataError(f"Missing required columns: {', '.join(missing)}")

    data = features.copy()
    data["Arrival_Date"] = pd.to_datetime(data["Arrival_Date"], errors="coerce")
    data["Modal_Price"] = pd.to_numeric(data["Modal_Price"], errors="coerce")
    data = data.dropna(subset=["Arrival_Date", *SERIES_KEYS, "Modal_Price"])
    data = data.sort_values([*SERIES_KEYS, "Arrival_Date"], kind="stable").reset_index(drop=True)
    target_column = f"target_price_{horizon_days}_day" if horizon_days == 1 else "target_price_7_days"
    data[target_column] = float("nan")

    for _, group in data.groupby(SERIES_KEYS, sort=False, dropna=False):
        price_by_date = group.set_index("Arrival_Date")["Modal_Price"]
        future_dates = group["Arrival_Date"] + pd.Timedelta(horizon_days, unit="D")
        targets = price_by_date.reindex(pd.DatetimeIndex(future_dates)).to_numpy()
        data.loc[group.index, target_column] = targets

    rows_before_filter = len(data)
    missing_targets = int(data[target_column].isna().sum())
    data = data.dropna(subset=[target_column]).reset_index(drop=True)
    return data, missing_targets


def _print_summary(result: TrainingDataResult) -> None:
    data = result.data
    date_range = (
        "no rows" if data.empty else
        f"{data['Arrival_Date'].min():%Y-%m-%d} to {data['Arrival_Date'].max():%Y-%m-%d}"
    )
    target = "target_price_1_day" if result.horizon_days == 1 else "target_price_7_days"
    print(f"\n{result.crop.title()} {result.horizon_days}-day training dataset")
    print(f"Total rows: {len(data)}")
    print(f"Date range: {date_range}")
    print(f"Market counts: {data['Market'].value_counts(dropna=False).to_dict()}")
    print(f"Variety counts: {data['Variety'].value_counts(dropna=False).to_dict()}")
    print(f"Missing target count ({target}): {int(data[target].isna().sum())}")
    print(f"Rows excluded for missing target: {result.missing_targets}")
    print(f"Saved: {result.output_path}")


def prepare_crop(crop: str, features_dir: Path = FEATURES_DIR,
                 output_dir: Path = TRAINING_DIR) -> list[TrainingDataResult]:
    """Build 1-day and 7-day datasets for one crop, skipping bad inputs cleanly."""
    normalized = crop.strip().lower()
    if normalized not in CROPS:
        raise ValueError(f"crop must be one of: {', '.join(CROPS)}")
    input_path = features_dir / f"mandi_prices_{normalized}_features.csv"
    if not input_path.is_file():
        warnings.warn(f"Missing feature dataset {input_path}; skipping {normalized}.", RuntimeWarning)
        return []
    try:
        features = pd.read_csv(input_path, encoding="utf-8-sig")
        # Validate the shared input before creating either horizon.
        build_training_dataset(features, 1)
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError,
            TrainingDataError) as exc:
        warnings.warn(f"Skipping {normalized}: could not process {input_path}: {exc}", RuntimeWarning)
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for horizon_days in (1, 7):
        data, missing_targets = build_training_dataset(features, horizon_days)
        output_path = output_dir / f"{normalized}_{horizon_days}_day_training.csv"
        data.to_csv(output_path, index=False, date_format="%Y-%m-%d")
        result = TrainingDataResult(
            normalized, horizon_days, input_path, output_path,
            len(data) + missing_targets, missing_targets, data,
        )
        _print_summary(result)
        results.append(result)
    return results


def run_pipeline(features_dir: Path = FEATURES_DIR,
                 output_dir: Path = TRAINING_DIR) -> list[TrainingDataResult]:
    """Prepare training datasets for each available crop and horizon."""
    results = []
    for crop in CROPS:
        results.extend(prepare_crop(crop, features_dir, output_dir))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--output-dir", type=Path, default=TRAINING_DIR)
    args = parser.parse_args(argv)
    results = run_pipeline(args.features_dir, args.output_dir)
    if not results:
        print("No training datasets generated; check engineered feature CSV inputs.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
