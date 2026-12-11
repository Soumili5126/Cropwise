"""Read valid crop, market, and variety options from project data files."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from django.conf import settings


class CatalogError(Exception):
    """A requested catalog could not be read from configured project data."""


def _read_registry() -> dict:
    path = Path(settings.ML_ENGINE_REGISTRY_PATH)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CatalogError(f"Could not read supported commodities from registry: {error}") from error
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise CatalogError("Model registry does not contain a models list.")
    return data


def supported_commodities() -> list[str]:
    """Return commodities supported by registered strategies."""
    entries = _read_registry()["models"]
    return sorted({str(item["crop"]).casefold() for item in entries
                   if isinstance(item, dict) and item.get("crop")})


def read_crop_data(commodity: str) -> pd.DataFrame:
    crop = commodity.strip().casefold()
    if crop not in supported_commodities():
        raise ValueError(f"Unsupported commodity {commodity!r}.")
    path = Path(settings.ML_ENGINE_PROCESSED_DIR) / f"mandi_prices_{crop}_cleaned.csv"
    if not path.is_file():
        raise CatalogError(f"Processed history is missing for {crop}: {path}")
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise CatalogError(f"Could not read processed history for {crop}: {error}") from error
    missing = {"Market", "Variety"} - set(frame.columns)
    if missing:
        raise CatalogError(f"Processed history for {crop} is missing columns: {sorted(missing)}")
    return frame


def markets_for(commodity: str) -> list[str]:
    data = read_crop_data(commodity)
    return sorted(data["Market"].dropna().astype(str).str.strip().loc[lambda values: values.ne("")].unique())


def varieties_for(commodity: str, market: str) -> list[str]:
    data = read_crop_data(commodity)
    exact_market = data["Market"].astype("string").eq(market)
    return sorted(
        data.loc[exact_market, "Variety"].dropna().astype(str).str.strip()
        .loc[lambda values: values.ne("")].unique()
    )
