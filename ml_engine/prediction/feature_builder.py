"""Read exact-series observations and build model inputs with project features."""

from __future__ import annotations

from pathlib import Path
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.features.engineer_features import BASE_COLUMNS, engineer_features
from ml_engine.models.train_models import CATEGORICAL_FEATURES

from .exceptions import (
    InsufficientHistoryError,
    InvalidPriceError,
    MissingFeaturesError,
    NoHistoricalObservationsError,
    UnknownMarketError,
    UnknownVarietyError,
)

FORBIDDEN_MODEL_FEATURES = (
    "Arrival_Date", "Commodity", "target_price_", "future", "next_price", "lead_price", "price_after",
)
POSITIVE_PRICE_COLUMN = "Modal_Price"
PRICE_UNIT = "INR/quintal"


class FeatureBuilder:
    """Construct the latest observation features from cleaned local history."""

    def __init__(self, processed_dir: Path) -> None:
        self.processed_dir = Path(processed_dir)

    def load_crop_history(self, crop: str) -> pd.DataFrame:
        path = self.processed_dir / f"mandi_prices_{crop}_cleaned.csv"
        if not path.is_file():
            raise NoHistoricalObservationsError(f"Cleaned history is missing: {path}")
        try:
            data = pd.read_csv(path, encoding="utf-8-sig")
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
            raise NoHistoricalObservationsError(f"Could not read cleaned history {path}: {error}") from error
        missing = sorted(set(BASE_COLUMNS) - set(data.columns))
        if missing:
            raise MissingFeaturesError(f"Cleaned history is missing required columns: {', '.join(missing)}")
        return data

    @staticmethod
    def latest_raw_observation(
        data: pd.DataFrame, commodity: str, market: str, variety: str,
        as_of_date: date | None = None,
    ) -> pd.Series:
        commodity_rows = data.loc[
            data["Commodity"].astype("string").str.strip().str.casefold().eq(commodity.casefold())
        ]
        if commodity_rows.empty:
            raise NoHistoricalObservationsError(f"No historical observations exist for commodity {commodity!r}.")
        market_rows = commodity_rows.loc[commodity_rows["Market"].astype("string").eq(market)]
        if market_rows.empty:
            markets = sorted(commodity_rows["Market"].dropna().astype(str).unique().tolist())
            raise UnknownMarketError(f"Unknown market {market!r} for {commodity}; available markets: {markets}.")
        series = market_rows.loc[market_rows["Variety"].astype("string").eq(variety)].copy()
        if series.empty:
            varieties = sorted(market_rows["Variety"].dropna().astype(str).unique().tolist())
            raise UnknownVarietyError(
                f"Unknown variety {variety!r} for market {market!r}; available varieties: {varieties}."
            )

        series["Arrival_Date"] = pd.to_datetime(series["Arrival_Date"], errors="coerce")
        if as_of_date is not None:
            series = series.loc[series["Arrival_Date"].dt.date <= as_of_date]
            if series.empty:
                raise NoHistoricalObservationsError(
                    f"No valid observations for {commodity!r}, {market!r}, {variety!r} on or before "
                    f"{as_of_date:%Y-%m-%d}."
                )
        if series["Arrival_Date"].notna().sum() == 0:
            raise NoHistoricalObservationsError("The requested series has no valid observation dates.")
        latest_date = series["Arrival_Date"].max()
        latest_rows = series.loc[series["Arrival_Date"].eq(latest_date)]
        if len(latest_rows) != 1:
            raise InvalidPriceError(
                f"Latest series date {latest_date:%Y-%m-%d} has {len(latest_rows)} records; refusing to combine them."
            )
        latest = latest_rows.iloc[0].copy()
        try:
            price = float(latest[POSITIVE_PRICE_COLUMN])
        except (TypeError, ValueError, KeyError) as error:
            raise InvalidPriceError("Latest Modal_Price is missing or non-numeric.") from error
        if not np.isfinite(price) or price <= 0:
            raise InvalidPriceError(f"Latest Modal_Price must be finite and positive; found {price!r}.")
        latest[POSITIVE_PRICE_COLUMN] = price
        return latest

    @staticmethod
    def build_latest_model_row(
        data: pd.DataFrame,
        commodity: str,
        market: str,
        variety: str,
        observation_date: pd.Timestamp,
        registry_entry: dict[str, Any],
    ) -> pd.DataFrame:
        """Use the existing feature engineer and preserve the registry's order."""
        feature_columns = registry_entry.get("feature_columns")
        if not isinstance(feature_columns, list) or not feature_columns:
            raise MissingFeaturesError("Registry entry has no model feature column list.")
        forbidden = [
            column for column in feature_columns
            if any(token.casefold() in str(column).casefold() for token in FORBIDDEN_MODEL_FEATURES)
        ]
        if forbidden:
            raise MissingFeaturesError(f"Registry contains forbidden model input columns: {forbidden}.")
        try:
            engineered = engineer_features(data)
        except (ValueError, KeyError) as error:
            raise MissingFeaturesError(f"Could not build model features from cleaned history: {error}") from error
        selection = (
            engineered["Commodity"].astype("string").str.strip().str.casefold().eq(commodity.casefold())
            & engineered["Market"].astype("string").eq(market)
            & engineered["Variety"].astype("string").eq(variety)
            & engineered["Arrival_Date"].eq(observation_date)
        )
        rows = engineered.loc[selection]
        if len(rows) != 1:
            raise NoHistoricalObservationsError(
                f"Feature builder produced {len(rows)} latest rows for the requested series/date."
            )
        row = rows.iloc[0]
        missing = [name for name in feature_columns if name not in row.index]
        if missing:
            raise MissingFeaturesError(f"Latest observation is missing model features: {missing}.")
        if pd.isna(row.get("previous_observation_price")):
            raise InsufficientHistoryError("XGBoost requires a previous available observation for this series.")

        values: dict[str, Any] = {}
        for name in feature_columns:
            value = row[name]
            if name in CATEGORICAL_FEATURES:
                values[name] = "<missing>" if pd.isna(value) else str(value)
                continue
            if pd.isna(value):
                # The existing training setup and XGBoost accept missing lag and
                # rolling values; keep them missing instead of inventing values.
                values[name] = np.nan
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError) as error:
                raise MissingFeaturesError(f"Model feature {name!r} is not numeric: {value!r}.") from error
            if not np.isfinite(numeric):
                raise MissingFeaturesError(f"Model feature {name!r} must be finite or missing.")
            values[name] = numeric

        raw_features = pd.DataFrame([values], columns=feature_columns)
        categorical = [name for name in CATEGORICAL_FEATURES if name in feature_columns]
        encoded = pd.get_dummies(raw_features, columns=categorical, dtype=float)
        expected_columns = registry_entry.get("encoded_model_input_columns")
        if not isinstance(expected_columns, list) or not expected_columns:
            raise MissingFeaturesError("Registry entry has no encoded model input column order.")
        unexpected = [
            column for column in expected_columns
            if any(token.casefold() in str(column).casefold() for token in FORBIDDEN_MODEL_FEATURES)
        ]
        if unexpected:
            raise MissingFeaturesError(f"Registry encoded schema contains forbidden columns: {unexpected}.")
        encoded = encoded.reindex(columns=expected_columns, fill_value=0)
        return encoded
