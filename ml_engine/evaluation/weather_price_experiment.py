"""Exploratory weather/price associations for explicitly mapped series only."""

from __future__ import annotations

import pandas as pd

WEATHER_FEATURES = (
    "rainfall_sum_previous_7_days_mm", "rainfall_sum_previous_30_days_mm",
    "temperature_mean_previous_7_days_c", "relative_humidity_mean_previous_7_days_percent",
    "wind_speed_mean_previous_7_days_m_s",
)


def analyze_weather_price_correlations(
    prices: pd.DataFrame,
    weather_features: pd.DataFrame,
    explicit_mapping: pd.DataFrame,
    *,
    minimum_pairs: int = 10,
) -> pd.DataFrame:
    """Report per-series Pearson/Spearman associations, never causal effects.

    `explicit_mapping` must contain exact crop, Market, Variety, and location ID
    columns. A weather location is never inferred from a market label.
    """
    if minimum_pairs < 2:
        raise ValueError("minimum_pairs must be at least 2.")
    map_columns = {"Commodity", "Market", "Variety", "location_id"}
    price_columns = {"Arrival_Date", "Commodity", "Market", "Variety", "Modal_Price"}
    feature_columns = {"issue_timestamp_utc", "location_id", *WEATHER_FEATURES}
    missing = sorted(map_columns - set(explicit_mapping.columns))
    if missing:
        raise ValueError(f"Explicit weather mapping is missing columns: {', '.join(missing)}.")
    missing = sorted(price_columns - set(prices.columns))
    if missing:
        raise ValueError(f"Price data is missing columns: {', '.join(missing)}.")
    missing = sorted(feature_columns - set(weather_features.columns))
    if missing:
        raise ValueError(f"Weather features are missing columns: {', '.join(missing)}.")
    keys = ["Commodity", "Market", "Variety"]
    if explicit_mapping.duplicated(keys).any():
        raise ValueError("Explicit weather mapping contains duplicate crop/market/variety keys.")
    if explicit_mapping[list(map_columns)].isna().any().any():
        raise ValueError("Explicit weather mappings must be complete.")
    data = prices.copy()
    data["issue_date"] = pd.to_datetime(data["Arrival_Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    features = weather_features.copy()
    features["issue_date"] = pd.to_datetime(features["issue_timestamp_utc"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
    mapped = data.merge(explicit_mapping, on=keys, how="inner", validate="many_to_one")
    joined = mapped.merge(features, on=["location_id", "issue_date"], how="inner", validate="many_to_one")
    rows: list[dict[str, object]] = []
    for (crop, market, variety, feature), group in joined.groupby([*keys, "location_id"], sort=True):
        del feature
        actual = pd.to_numeric(group["Modal_Price"], errors="coerce")
        for column in WEATHER_FEATURES:
            paired = pd.DataFrame({"price": actual, "weather": pd.to_numeric(group[column], errors="coerce")}).dropna()
            count = len(paired)
            rows.append({
                "Commodity": crop, "Market": market, "Variety": variety,
                "weather_feature": column, "paired_observations": count,
                "pearson_correlation": float(paired["price"].corr(paired["weather"], method="pearson"))
                if count >= minimum_pairs and paired["weather"].nunique() > 1 and paired["price"].nunique() > 1 else None,
                "spearman_correlation": float(paired["price"].corr(paired["weather"], method="spearman"))
                if count >= minimum_pairs and paired["weather"].nunique() > 1 and paired["price"].nunique() > 1 else None,
                "interpretation": "exploratory association; not causal; confounding factors are not controlled",
            })
    return pd.DataFrame(rows)
