"""Reproducible per-series quality summaries for raw and cleaned mandi data."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

QUALITY_KEYS = ("Commodity", "Market", "Variety")
QUALITY_REQUIRED = ("Arrival_Date", *QUALITY_KEYS, "Min_Price", "Modal_Price", "Max_Price", "Grade")
DEFAULT_STALE_DAYS = 30
DEFAULT_TRAINING_OBSERVATIONS = 30
ANOMALY_JUMP_PERCENT = 50.0


def _same_value(series: pd.Series, value: object) -> pd.Series:
    return series.isna() if pd.isna(value) else series.eq(value)


def _display(value: object) -> str:
    return "<missing>" if pd.isna(value) else str(value)


def _series_anomalies(series: pd.DataFrame) -> tuple[int, str]:
    if series.empty:
        return 0, ""
    data = series.copy()
    data["Arrival_Date"] = pd.to_datetime(data["Arrival_Date"], errors="coerce")
    data["Modal_Price"] = pd.to_numeric(data["Modal_Price"], errors="coerce")
    data = data.dropna(subset=["Arrival_Date", "Modal_Price"]).sort_values("Arrival_Date", kind="stable")
    flags: dict[str, set[str]] = {}
    previous = data["Modal_Price"].shift(1)
    changes = (data["Modal_Price"] / previous - 1.0) * 100.0
    for index in data.index[(changes.abs() > ANOMALY_JUMP_PERCENT).fillna(False)]:
        flags.setdefault(data.loc[index, "Arrival_Date"].strftime("%Y-%m-%d"), set()).add("price_change_over_50_percent")
    if len(data) >= 4:
        q1, q3 = data["Modal_Price"].quantile([0.25, 0.75])
        spread = q3 - q1
        if spread > 0:
            outliers = data.loc[
                (data["Modal_Price"] < q1 - 1.5 * spread)
                | (data["Modal_Price"] > q3 + 1.5 * spread)
            ]
            for _, row in outliers.iterrows():
                flags.setdefault(row["Arrival_Date"].strftime("%Y-%m-%d"), set()).add("price_outside_1_5_iqr")
    summary = "; ".join(
        f"{day}:{'+'.join(sorted(kinds))}" for day, kinds in sorted(flags.items())[:20]
    )
    return len(flags), summary


def build_crop_quality_report(
    source: pd.DataFrame,
    cleaned: pd.DataFrame,
    crop: str,
    *,
    as_of_date: date | None = None,
    stale_after_days: int = DEFAULT_STALE_DAYS,
    minimum_training_observations: int = DEFAULT_TRAINING_OBSERVATIONS,
) -> pd.DataFrame:
    """Return one privacy-safe quality row per exact commodity/market/variety.

    Price anomalies are reported as investigation flags and never removed here.
    Invalid records are counted from required fields, prices, crop scope and
    source eligibility rules. The cleaned row count is the distinct usable
    observation count after source aggregation.
    """
    missing_columns = [column for column in QUALITY_REQUIRED if column not in source]
    if missing_columns:
        raise ValueError(f"Quality report is missing source columns: {', '.join(missing_columns)}")
    raw = source.copy()
    dates = pd.to_datetime(raw["Arrival_Date"], dayfirst=True, errors="coerce")
    price_columns = ["Min_Price", "Modal_Price", "Max_Price"]
    prices = raw[price_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    nonempty = pd.DataFrame({
        column: raw[column].astype("string").str.strip().ne("").fillna(False)
        for column in (*QUALITY_KEYS, "Grade")
    })
    fields_present = dates.notna() & nonempty.all(axis=1)
    price_valid = (
        np.isfinite(prices).all(axis=1)
        & (prices > 0).all(axis=1)
        & (prices[:, 0] <= prices[:, 1])
        & (prices[:, 1] <= prices[:, 2])
    )
    valid_data = fields_present & pd.Series(price_valid, index=raw.index)
    in_crop = raw["Commodity"].astype("string").str.strip().str.casefold().eq(crop.casefold()).fillna(False)
    faq = raw["Grade"].astype("string").str.strip().str.upper().eq("FAQ").fillna(False)
    onion_red = (
        raw["Commodity"].astype("string").str.strip().str.casefold().eq("onion")
        & raw["Variety"].astype("string").str.strip().str.casefold().eq("red")
    ).fillna(False)
    usable = valid_data & in_crop & faq & ~onion_red
    raw["_quality_date"] = dates
    raw["_quality_usable"] = usable
    raw["_quality_price_signature"] = [tuple(row) for row in prices]

    if cleaned.empty:
        clean = cleaned.copy()
    else:
        clean = cleaned.copy()
        clean["Arrival_Date"] = pd.to_datetime(clean["Arrival_Date"], errors="coerce")
    report_date = as_of_date or date.today()

    rows: list[dict[str, object]] = []
    group_iterator = raw.groupby(list(QUALITY_KEYS), sort=True, dropna=False)
    for key, group in group_iterator:
        key_values = key if isinstance(key, tuple) else (key,)
        selected_clean = clean
        for column, value in zip(QUALITY_KEYS, key_values):
            if column in selected_clean:
                selected_clean = selected_clean.loc[_same_value(selected_clean[column], value)]
            else:
                selected_clean = selected_clean.iloc[0:0]
        valid_source = group.loc[group["_quality_usable"]]
        valid_duplicate_keys = valid_source.assign(Arrival_Date=valid_source["_quality_date"])
        duplicate_count = int(valid_duplicate_keys.duplicated(["Arrival_Date", *QUALITY_KEYS]).sum())
        grouped_conflicts = valid_source.groupby(["_quality_date", "Market", "Commodity", "Variety"], dropna=False)[
            "_quality_price_signature"
        ].nunique()
        conflict_count = int((grouped_conflicts > 1).sum())
        missing_field_rows = int((~fields_present.loc[group.index]).sum())
        latest = selected_clean["Arrival_Date"].max() if not selected_clean.empty else pd.NaT
        if pd.notna(latest):
            age = report_date - latest.date()
            freshness = "future_dated" if age.days < 0 else "fresh" if age.days <= stale_after_days else "stale"
        else:
            age = None
            freshness = "missing"
        anomaly_count, anomaly_dates = _series_anomalies(selected_clean)
        valid_count = len(selected_clean)
        rows.append({
            "crop": crop.casefold(),
            "report_date": report_date.isoformat(),
            "commodity_label": _display(key_values[0]),
            "market": _display(key_values[1]),
            "variety": _display(key_values[2]),
            "total_source_rows": len(group),
            "valid_source_rows": int(valid_source["_quality_usable"].sum()),
            "valid_observations": valid_count,
            "invalid_observations": int((~valid_data.loc[group.index]).sum()),
            "ineligible_source_rows": int((valid_data.loc[group.index] & ~group["_quality_usable"]).sum()),
            "duplicate_observations": duplicate_count,
            "conflicting_observation_keys": conflict_count,
            "missing_required_field_rows": missing_field_rows,
            "latest_observation_date": latest.strftime("%Y-%m-%d") if pd.notna(latest) else "",
            "days_since_latest": age.days if age is not None else "",
            "freshness_status": freshness,
            "anomaly_count": anomaly_count,
            "anomaly_flags": anomaly_dates,
            "suitable_for_training_preparation": valid_count >= minimum_training_observations,
        })

    return pd.DataFrame(rows)
