"""Generate leakage-safe time-series features from cleaned crop datasets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import warnings

import pandas as pd

from ml_engine.data_collection.atomic_publish import atomic_publish_dataframes

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
FEATURES_DIR = PROCESSED_DIR / "features"
CROPS = ("potato", "tomato", "onion")
BASE_COLUMNS = [
    "Arrival_Date", "Commodity", "Market", "Variety", "Min_Price", "Modal_Price",
    "Max_Price", "Source_Record_Count",
]
SERIES_KEYS = ["Commodity", "Market", "Variety"]
FEATURE_COLUMNS = [
    "year", "month", "day", "day_of_week", "day_of_year", "is_weekend",
    "previous_observation_price", "price_7_days_earlier", "price_30_days_earlier",
    "rolling_mean_previous_7_days", "rolling_mean_previous_30_days",
]


class FeatureEngineeringError(ValueError):
    """Raised when a cleaned dataset is missing required data."""


@dataclass
class FeatureResult:
    crop: str
    input_path: Path
    output_path: Path
    data: pd.DataFrame


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add calendar and historical price features independently per series."""
    missing = sorted(set(BASE_COLUMNS) - set(frame.columns))
    if missing:
        raise FeatureEngineeringError(f"Missing required columns: {', '.join(missing)}")
    data = frame.copy()
    data["Arrival_Date"] = pd.to_datetime(data["Arrival_Date"], errors="coerce")
    data["Modal_Price"] = pd.to_numeric(data["Modal_Price"], errors="coerce")
    data = data.dropna(subset=["Arrival_Date", *SERIES_KEYS, "Modal_Price"])
    data = data.sort_values([*SERIES_KEYS, "Arrival_Date"], kind="stable").reset_index(drop=True)

    dates = data["Arrival_Date"]
    data["year"] = dates.dt.year
    data["month"] = dates.dt.month
    data["day"] = dates.dt.day
    data["day_of_week"] = dates.dt.day_of_week
    data["day_of_year"] = dates.dt.day_of_year
    data["is_weekend"] = dates.dt.day_of_week >= 5

    # Avoid groupby.apply here: pandas versions differ in whether apply passes
    # grouping columns to the function and whether they survive its result.
    # Assign feature values back by the source row indices so all base columns,
    # including Commodity, remain in the original frame.
    for column in FEATURE_COLUMNS[6:]:
        data[column] = float("nan")

    def add_series_features(series: pd.DataFrame) -> pd.DataFrame:
        price = series.set_index("Arrival_Date")["Modal_Price"]
        feature_frame = pd.DataFrame(index=price.index)
        feature_frame["previous_observation_price"] = price.shift(1).to_numpy()
        feature_frame["price_7_days_earlier"] = price.reindex(price.index - pd.Timedelta(7, unit="D")).to_numpy()
        feature_frame["price_30_days_earlier"] = price.reindex(price.index - pd.Timedelta(30, unit="D")).to_numpy()
        indexed = price.to_frame("Modal_Price")
        feature_frame["rolling_mean_previous_7_days"] = indexed["Modal_Price"].rolling(
            "7D", closed="left", min_periods=1
        ).mean().to_numpy()
        feature_frame["rolling_mean_previous_30_days"] = indexed["Modal_Price"].rolling(
            "30D", closed="left", min_periods=1
        ).mean().to_numpy()
        return feature_frame

    for _, group in data.groupby(SERIES_KEYS, sort=False, dropna=False):
        feature_frame = add_series_features(group)
        data.loc[group.index, FEATURE_COLUMNS[6:]] = feature_frame.to_numpy()

    return data.sort_values(["Arrival_Date", *SERIES_KEYS], kind="stable").reset_index(drop=True)


def process_crop(crop: str, processed_dir: Path = PROCESSED_DIR,
                 output_dir: Path = FEATURES_DIR) -> FeatureResult | None:
    """Generate one crop's feature CSV; missing or malformed inputs are skipped."""
    normalized = crop.strip().lower()
    if normalized not in CROPS:
        raise ValueError(f"crop must be one of: {', '.join(CROPS)}")
    input_path = processed_dir / f"mandi_prices_{normalized}_cleaned.csv"
    if not input_path.is_file():
        warnings.warn(f"Missing cleaned dataset {input_path}; skipping {normalized}.", RuntimeWarning)
        return None
    try:
        frame = pd.read_csv(input_path, encoding="utf-8-sig")
        data = engineer_features(frame)
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError,
            FeatureEngineeringError) as exc:
        warnings.warn(f"Skipping {normalized}: could not process {input_path}: {exc}", RuntimeWarning)
        return None
    if data.empty:
        warnings.warn(f"Skipping {normalized}: generated feature dataset is empty; prior output is preserved.", RuntimeWarning)
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"mandi_prices_{normalized}_features.csv"
    try:
        atomic_publish_dataframes({output_path: data})
    except (OSError, ValueError) as exc:
        warnings.warn(f"Skipping {normalized}: could not safely publish features: {exc}", RuntimeWarning)
        return None
    missing_features = data[FEATURE_COLUMNS].isna().sum().to_dict()
    print(f"\n{normalized.title()} feature summary")
    print(f"Rows: {len(data)}; feature columns generated: {', '.join(FEATURE_COLUMNS)}")
    print(f"Missing feature values: {missing_features}")
    print(f"Saved: {output_path}")
    return FeatureResult(normalized, input_path, output_path, data)


def run_pipeline(processed_dir: Path = PROCESSED_DIR,
                 output_dir: Path = FEATURES_DIR) -> list[FeatureResult]:
    """Generate features for each available cleaned crop dataset."""
    results = []
    for crop in CROPS:
        result = process_crop(crop, processed_dir, output_dir)
        if result is not None:
            results.append(result)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=FEATURES_DIR)
    args = parser.parse_args(argv)
    results = run_pipeline(args.processed_dir, args.output_dir)
    if not results:
        print("No feature datasets generated; check cleaned CSV inputs.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
