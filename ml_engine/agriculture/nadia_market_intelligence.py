"""Research-only historical price intelligence for the qualified Nadia onion pilot."""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.agriculture.district_market_pilot import PILOT_DIR

OUTPUT_DIR = PILOT_DIR / "market_intelligence"
SOURCE_NAME = "historical_observations.csv"
READINESS_NAME = "descriptive_readiness.csv"
CONFLICTS_NAME = "conflicting_observations.csv"
SOURCE_FIELDS = [
    "Arrival_Date", "Commodity", "Commodity_Code", "District", "Grade",
    "Market", "Max_Price", "Min_Price", "Modal_Price", "State", "Variety",
]
SERIES_KEYS = ["market_exact", "variety_exact"]
REPORT_NAMES = [
    "market_series_summary.csv", "market_summary.csv", "variety_summary.csv",
    "monthly_price_summary.csv", "yearly_price_summary.csv", "price_changes.csv",
    "market_comparisons.csv", "matched_market_dates.csv", "volatility_report.csv",
    "observation_coverage.csv", "missing_observation_intervals.csv",
    "historical_rankings.csv", "seasonal_patterns.csv", "repeated_price_levels.csv",
]


def _bool_series(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.casefold().isin({"true", "1", "yes"})


def eligible_series(readiness: pd.DataFrame) -> set[tuple[str, str]]:
    """Return only exact market/variety labels approved for descriptive use."""
    required = {"market_exact", "variety_exact"}
    if missing := sorted(required - set(readiness.columns)):
        raise ValueError(f"Readiness data missing columns: {', '.join(missing)}")
    if "descriptive_ready" in readiness:
        keep = _bool_series(readiness.descriptive_ready)
    elif "classification" in readiness:
        keep = readiness.classification.astype(str).eq("suitable_for_historical_visualization")
    else:
        raise ValueError("Readiness data needs descriptive_ready or classification")
    return set(
        readiness.loc[keep, SERIES_KEYS].astype(str).itertuples(index=False, name=None)
    )


def _normalized_conflict_keys(conflicts: pd.DataFrame) -> set[tuple[str, str, str]]:
    if conflicts.empty:
        return set()
    def choose(*names: str) -> str | None:
        return next((name for name in names if name in conflicts.columns), None)

    date_col = choose("arrival_date", "observation_date", "Arrival_Date")
    market_col = choose("market_exact", "Market")
    variety_col = choose("variety_exact", "Variety")
    if not date_col or not market_col or not variety_col:
        raise ValueError("Conflict table must identify date, exact market and exact variety")
    dates = pd.to_datetime(conflicts[date_col], dayfirst=True, errors="coerce").dt.strftime("%Y-%m-%d")
    return set(zip(dates, conflicts[market_col].astype(str), conflicts[variety_col].astype(str)))


def prepare_observations(
    source: pd.DataFrame, readiness: pd.DataFrame, conflicts: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Select approved exact series and remove every conflicted observation key."""
    missing = sorted(set(SOURCE_FIELDS) - set(source.columns))
    if missing:
        raise ValueError(f"Historical observations missing columns: {', '.join(missing)}")
    approved = eligible_series(readiness)
    if not approved:
        raise ValueError("No descriptively qualified series were selected")

    # Exact duplicate rows are redundant source copies; preserve distinct variants as conflicts.
    data = source.drop_duplicates(subset=SOURCE_FIELDS, keep="first").copy()
    data["_date"] = pd.to_datetime(data.Arrival_Date, dayfirst=True, errors="coerce").dt.normalize()
    data = data.loc[data._date.notna()].copy()
    data["_date_iso"] = data._date.dt.strftime("%Y-%m-%d")
    data["market_exact"] = data.Market.astype(str)
    data["variety_exact"] = data.Variety.astype(str)
    data["modal_price"] = pd.to_numeric(
        data["Modal_Price_numeric"] if "Modal_Price_numeric" in data else data.Modal_Price,
        errors="coerce",
    )
    data["minimum_price"] = pd.to_numeric(
        data["Min_Price_numeric"] if "Min_Price_numeric" in data else data.Min_Price,
        errors="coerce",
    )
    data["maximum_price"] = pd.to_numeric(
        data["Max_Price_numeric"] if "Max_Price_numeric" in data else data.Max_Price,
        errors="coerce",
    )
    approved_index = pd.MultiIndex.from_tuples(approved, names=SERIES_KEYS)
    row_index = pd.MultiIndex.from_frame(data[SERIES_KEYS])
    data = data.loc[
        data["District"].astype(str).str.casefold().eq("nadia")
        & data["Commodity"].astype(str).str.casefold().eq("onion")
        & row_index.isin(approved_index)
    ].copy()

    declared_conflicts = _normalized_conflict_keys(conflicts)
    # Detect a conflict from the locally retained source rows too, so omitted keys cannot leak in.
    key = ["_date_iso", "market_exact", "variety_exact"]
    conflicting_groups = data.groupby(key, dropna=False).size()
    derived_conflicts = set(conflicting_groups[conflicting_groups.gt(1)].index.tolist())
    all_conflicts = declared_conflicts | derived_conflicts
    data["_key"] = list(zip(data._date_iso, data.market_exact, data.variety_exact))
    conflict_mask = data._key.isin(all_conflicts)
    excluded_conflict_rows = int(conflict_mask.sum())
    data = data.loc[~conflict_mask].copy()
    valid = (
        data.modal_price.notna() & data.minimum_price.notna() & data.maximum_price.notna()
        & data.modal_price.gt(0) & data.minimum_price.le(data.modal_price)
        & data.modal_price.le(data.maximum_price)
    )
    excluded_invalid_rows = int((~valid).sum())
    data = data.loc[valid].copy()
    data = data.sort_values(["market_exact", "variety_exact", "_date"], kind="stable")
    if data.duplicated(["market_exact", "variety_exact", "_date"]).any():
        raise ValueError("More than one observation remains for an exact series/date key")

    expected_column = "valid_conflict_free_observations"
    if expected_column in readiness:
        expected_mask = (
            _bool_series(readiness["descriptive_ready"])
            if "descriptive_ready" in readiness
            else readiness.classification.eq("suitable_for_historical_visualization")
        )
        expected = readiness.loc[expected_mask, SERIES_KEYS + [expected_column]]
        counts = data.groupby(SERIES_KEYS).size().to_dict()
        for row in expected.itertuples(index=False):
            observed_count = counts.get((str(row.market_exact), str(row.variety_exact)), 0)
            if observed_count != int(row.valid_conflict_free_observations):
                raise ValueError(
                    f"Qualified count mismatch for {row.market_exact}/{row.variety_exact}: "
                    f"expected {row.valid_conflict_free_observations}, got {observed_count}"
                )
    audit = {
        "approved_series_count": len(approved),
        "selected_series_count": int(data.groupby(SERIES_KEYS).ngroups),
        "source_rows_after_exact_deduplication": int(len(source.drop_duplicates(subset=SOURCE_FIELDS))),
        "conflicted_keys_excluded": len(all_conflicts),
        "conflicted_rows_excluded_from_selected_series": excluded_conflict_rows,
        "invalid_price_rows_excluded": excluded_invalid_rows,
        "analysis_observation_rows": int(len(data)),
    }
    data = data.drop(columns=["_key"])
    return data, audit


def _mad(values: pd.Series) -> float:
    center = values.median()
    return float((values - center).abs().median())


def _series_key_text(market: str, variety: str) -> str:
    return f"{market} | {variety}"


def _series_frame(group: pd.DataFrame) -> pd.DataFrame:
    return group.sort_values("_date").copy()


def summarize_series(
    data: pd.DataFrame,
) -> tuple[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    summaries, changes, volatility, coverage, gaps, repeated = [], [], [], [], [], []
    group_cols = ["market_exact", "variety_exact"]
    for (market, variety), raw in data.groupby(group_cols, sort=True):
        group = _series_frame(raw)
        prices = group.modal_price.astype(float)
        dates = group._date
        delta = prices.diff()
        pct = prices.pct_change(fill_method=None) * 100
        elapsed = dates.diff().dt.days
        summary = {
            "market_exact": market, "variety_exact": variety,
            "first_observation_date": dates.iloc[0].date().isoformat(),
            "latest_observation_date": dates.iloc[-1].date().isoformat(),
            "observations": int(len(group)), "distinct_observation_dates": int(dates.nunique()),
            "average_modal_price_inr_per_quintal": float(prices.mean()),
            "median_modal_price_inr_per_quintal": float(prices.median()),
            "minimum_modal_price_inr_per_quintal": float(prices.min()),
            "maximum_modal_price_inr_per_quintal": float(prices.max()),
            "price_range_inr_per_quintal": float(prices.max() - prices.min()),
            "price_std_dev_inr_per_quintal": float(prices.std(ddof=1)) if len(prices) > 1 else 0.0,
            "price_mad_inr_per_quintal": _mad(prices),
            "observed_span_calendar_days": int((dates.iloc[-1] - dates.iloc[0]).days + 1),
            "consecutive_observation_intervals": int(elapsed.notna().sum()),
            "median_days_between_observations": float(elapsed.dropna().median()) if elapsed.notna().any() else np.nan,
            "source_dataset": SOURCE_NAME,
        }
        summaries.append(summary)
        valid_delta = delta.notna()
        for pos in range(1, len(group)):
            previous, current = group.iloc[pos - 1], group.iloc[pos]
            change = float(current.modal_price - previous.modal_price)
            pct_change = float(change / previous.modal_price * 100) if previous.modal_price else np.nan
            days = int((current._date - previous._date).days)
            changes.append({
                "market_exact": market, "variety_exact": variety,
                "previous_observation_date": previous._date.date().isoformat(),
                "observation_date": current._date.date().isoformat(),
                "previous_modal_price_inr_per_quintal": float(previous.modal_price),
                "modal_price_inr_per_quintal": float(current.modal_price),
                "change_inr_per_quintal_between_observations": change,
                "percent_change_between_observations": pct_change,
                "calendar_days_elapsed": days,
                "change_semantics": "consecutive valid observations; not a calendar-day change; missing dates are not filled",
            })
        pct_values = pct.dropna().replace([np.inf, -np.inf], np.nan).dropna()
        delta_values = delta.dropna()
        abs_pct = pct_values.abs()
        volatility.append({
            "market_exact": market, "variety_exact": variety,
            "first_observation_date": dates.iloc[0].date().isoformat(),
            "latest_observation_date": dates.iloc[-1].date().isoformat(),
            "observations": len(group), "price_std_dev_inr_per_quintal": summary["price_std_dev_inr_per_quintal"],
            "price_mad_inr_per_quintal": summary["price_mad_inr_per_quintal"],
            "consecutive_observation_changes": int(len(delta_values)),
            "std_dev_change_inr_per_quintal": float(delta_values.std(ddof=1)) if len(delta_values) > 1 else 0.0,
            "median_absolute_change_inr_per_quintal": float(delta_values.abs().median()) if len(delta_values) else np.nan,
            "median_absolute_percent_change_between_observations": float(abs_pct.median()) if len(abs_pct) else np.nan,
            "p95_absolute_percent_change_between_observations": float(abs_pct.quantile(0.95)) if len(abs_pct) else np.nan,
            "volatility_semantics": "unannualized changes between consecutive valid observations; intervals may span multiple calendar days",
        })
        span_days = int((dates.iloc[-1] - dates.iloc[0]).days + 1)
        interval = dates.diff().dt.days.dropna()
        coverage.append({
            "market_exact": market, "variety_exact": variety,
            "first_observation_date": dates.iloc[0].date().isoformat(),
            "latest_observation_date": dates.iloc[-1].date().isoformat(),
            "observations": int(len(group)), "calendar_days_inclusive": span_days,
            "observed_date_coverage_percent": float(len(group) / span_days * 100),
            "missing_calendar_dates_inside_span": max(span_days - int(len(group)), 0),
            "intervals_with_missing_calendar_dates": int(interval.gt(1).sum()),
            "longest_days_between_observations": int(interval.max()) if len(interval) else 0,
            "largest_unobserved_calendar_gap_days": max(int(interval.max()) - 1, 0) if len(interval) else 0,
            "missing_days_are_not_zero_or_closure": True,
        })
        for idx in range(1, len(group)):
            days = int(interval.iloc[idx - 1])
            if days > 1:
                gaps.append({
                    "market_exact": market, "variety_exact": variety,
                    "previous_observation_date": dates.iloc[idx - 1].date().isoformat(),
                    "next_observation_date": dates.iloc[idx].date().isoformat(),
                    "calendar_days_between_observations": days,
                    "unobserved_calendar_dates": days - 1,
                    "interpretation": "no observation in this dataset; not evidence of unchanged price or market closure",
                })
        level_counts = group.groupby("modal_price", sort=True).size()
        for price, count in level_counts.items():
            if count > 1:
                repeated.append({
                    "market_exact": market, "variety_exact": variety,
                    "modal_price_inr_per_quintal": float(price), "observations_at_level": int(count),
                    "share_of_series_observations_percent": float(count / len(group) * 100),
                })
    changes_df = pd.DataFrame(changes)
    return (
        pd.DataFrame(summaries), changes_df, pd.DataFrame(volatility),
        pd.DataFrame(coverage),
    ), pd.DataFrame(gaps), pd.DataFrame(repeated)


def period_summaries(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = data.copy()
    frame["year"] = frame._date.dt.year
    frame["month"] = frame._date.dt.month
    frame["year_month"] = frame._date.dt.to_period("M").astype(str)
    group = ["market_exact", "variety_exact"]
    monthly = frame.groupby(group + ["year_month"], sort=True).agg(
        observations=("modal_price", "size"), mean_modal_price_inr_per_quintal=("modal_price", "mean"),
        median_modal_price_inr_per_quintal=("modal_price", "median"),
        minimum_modal_price_inr_per_quintal=("modal_price", "min"),
        maximum_modal_price_inr_per_quintal=("modal_price", "max"),
    ).reset_index()
    monthly["period_semantics"] = "calendar month; missing dates are absent, not filled"
    yearly = frame.groupby(group + ["year"], sort=True).agg(
        observations=("modal_price", "size"), mean_modal_price_inr_per_quintal=("modal_price", "mean"),
        median_modal_price_inr_per_quintal=("modal_price", "median"),
        minimum_modal_price_inr_per_quintal=("modal_price", "min"),
        maximum_modal_price_inr_per_quintal=("modal_price", "max"),
    ).reset_index()
    yearly["period_semantics"] = "calendar year; uneven reporting coverage must be considered"
    monthofyear = frame.groupby(group + ["month"], sort=True).agg(
        observations=("modal_price", "size"), distinct_years=("year", "nunique"),
        median_modal_price_inr_per_quintal=("modal_price", "median"),
        mean_modal_price_inr_per_quintal=("modal_price", "mean"),
        distinct_year_months=("year_month", "nunique"),
    ).reset_index()
    support = monthofyear.assign(month_supported=lambda d: d.distinct_years.ge(3) & d.distinct_year_months.ge(3))
    supported_rows = []
    for (market, variety), rows in support.groupby(group, sort=True):
        by_month = rows.set_index("month")
        all_months = set(by_month.index) == set(range(1, 13))
        enough = all_months and bool(by_month.month_supported.all())
        values = by_month.median_modal_price_inr_per_quintal if all_months else pd.Series(dtype=float)
        supported_rows.append({
            "market_exact": market, "variety_exact": variety,
            "seasonal_pattern_supported": enough,
            "months_with_at_least_three_years_and_periods": int(rows.month_supported.sum()),
            "months_observed": int(rows.month.nunique()),
            "monthly_median_range_inr_per_quintal": float(values.max() - values.min()) if enough else np.nan,
            "monthly_median_low_month": int(values.idxmin()) if enough else None,
            "monthly_median_high_month": int(values.idxmax()) if enough else None,
            "interpretation": "descriptive historical month-of-year pattern only; does not imply recurrence",
        })
    return monthly, yearly, monthofyear, pd.DataFrame(supported_rows)


def market_comparisons(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    records, matched_rows = [], []
    for variety, variety_data in data.groupby("variety_exact", sort=True):
        markets = sorted(variety_data.market_exact.unique())
        for market_a, market_b in itertools.combinations(markets, 2):
            a = variety_data.loc[variety_data.market_exact.eq(market_a)].set_index("_date").modal_price.sort_index()
            b = variety_data.loc[variety_data.market_exact.eq(market_b)].set_index("_date").modal_price.sort_index()
            dates = a.index.intersection(b.index).sort_values()
            if not len(dates):
                continue
            a_values, b_values = a.loc[dates].astype(float), b.loc[dates].astype(float)
            differences = a_values - b_values
            matched_span = int((dates[-1] - dates[0]).days + 1)
            union_count = len(a.index.union(b.index))
            enough = len(dates) >= 12 and matched_span >= 90
            records.append({
                "market_a_exact": market_a, "market_b_exact": market_b,
                "variety_exact": variety, "matched_dates": len(dates),
                "matched_start_date": dates[0].date().isoformat(), "matched_end_date": dates[-1].date().isoformat(),
                "matched_span_calendar_days": matched_span,
                "date_overlap_percent_of_union": float(len(dates) / union_count * 100) if union_count else np.nan,
                "mean_price_a_minus_b_inr_per_quintal": float(differences.mean()),
                "median_price_a_minus_b_inr_per_quintal": float(differences.median()),
                "median_absolute_paired_price_difference_inr_per_quintal": float(differences.abs().median()),
                "matched_dates_a_lower_price": int((differences < 0).sum()),
                "matched_dates_equal_price": int((differences == 0).sum()),
                "matched_dates_a_higher_price": int((differences > 0).sum()),
                "price_std_a_on_matched_dates": float(a_values.std(ddof=1)) if len(a_values) > 1 else 0.0,
                "price_std_b_on_matched_dates": float(b_values.std(ddof=1)) if len(b_values) > 1 else 0.0,
                "comparison_eligible_for_descriptive_ranking": bool(enough),
                "eligibility_rule": "at least 12 exact matched dates spanning at least 90 calendar days",
                "interpretation": "same variety and exact matched observation dates; historical price only, not a buy-market recommendation",
            })
            for day, av, bv, diff in zip(dates, a_values, b_values, differences):
                matched_rows.append({
                    "market_a_exact": market_a, "market_b_exact": market_b,
                    "variety_exact": variety, "observation_date": day.date().isoformat(),
                    "modal_price_a_inr_per_quintal": float(av),
                    "modal_price_b_inr_per_quintal": float(bv),
                    "price_a_minus_b_inr_per_quintal": float(diff),
                })
    return pd.DataFrame(records), pd.DataFrame(matched_rows)


def historical_rankings(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variety, variety_data in data.groupby("variety_exact", sort=True):
        series = {m: g.sort_values("_date") for m, g in variety_data.groupby("market_exact", sort=True)}
        cohort: dict[str, pd.DataFrame] = {}
        common_start = common_end = None
        best_score: tuple[int, int, int] | None = None
        # Select the largest set of exact markets that shares a sufficiently observed common window.
        for size in range(len(series), 1, -1):
            for market_subset in itertools.combinations(sorted(series), size):
                start = max(series[m]._date.min() for m in market_subset)
                end = min(series[m]._date.max() for m in market_subset)
                span = int((end - start).days + 1) if end >= start else 0
                if span < 90:
                    continue
                subset_frames = {
                    market: series[market].loc[series[market]._date.between(start, end)]
                    for market in market_subset
                }
                if any(
                    len(group) < 12 or int((group._date.max() - group._date.min()).days + 1) < 90
                    for group in subset_frames.values()
                ):
                    continue
                score = (len(market_subset), span, int(end.value))
                if best_score is None or score > best_score:
                    best_score = score
                    cohort, common_start, common_end = subset_frames, start, end

        candidates = {}
        for market, common in cohort.items():
            prices = common.modal_price.astype(float)
            changes = prices.pct_change(fill_method=None).dropna().abs() * 100
            candidates[market] = {
                "observations_in_common_window": int(len(common)),
                "median_price": float(prices.median()),
                "std_dev_price": float(prices.std(ddof=1)) if len(prices) > 1 else 0.0,
                "std_dev_consecutive_change": float(prices.diff().dropna().std(ddof=1)) if len(prices.diff().dropna()) > 1 else 0.0,
                "median_abs_pct_change": float(changes.median()) if len(changes) else np.nan,
                "coverage_percent": float(len(common) / (int((common_end - common_start).days) + 1) * 100),
            }
        ranking_possible = len(candidates) >= 2
        ranks: dict[str, dict[str, int]] = {m: {} for m in candidates}
        if ranking_possible:
            ranking_specs = (
                ("median_price_high", "median_price", True),
                ("median_price_low", "median_price", False),
                ("std_dev_change", "std_dev_consecutive_change", True),
                ("median_abs_pct_change", "median_abs_pct_change", False),
                ("coverage_percent", "coverage_percent", True),
            )
            for rank_key, metric, reverse in ranking_specs:
                ordered = sorted(candidates, key=lambda m: candidates[m][metric], reverse=reverse)
                for rank, market in enumerate(ordered, 1):
                    ranks[market][rank_key] = rank
        for market, group in series.items():
            candidate = candidates.get(market)
            rows.append({
                "market_exact": market, "variety_exact": variety,
                "common_window_start": common_start.date().isoformat() if common_start is not None else None,
                "common_window_end": common_end.date().isoformat() if common_end is not None else None,
                "ranking_eligible": bool(ranking_possible and candidate is not None),
                "ranking_ineligibility_reason": "" if ranking_possible and candidate is not None else (
                    "not part of a common-window cohort with at least two qualifying exact markets"
                ),
                "comparison_cohort_markets_exact": "; ".join(sorted(cohort)),
                "common_window_observations": candidate["observations_in_common_window"] if candidate else 0,
                "median_modal_price_inr_per_quintal": candidate["median_price"] if candidate else np.nan,
                "price_std_dev_inr_per_quintal": candidate["std_dev_price"] if candidate else np.nan,
                "std_dev_consecutive_observation_change_inr_per_quintal": candidate["std_dev_consecutive_change"] if candidate else np.nan,
                "median_absolute_percent_change_between_observations": candidate["median_abs_pct_change"] if candidate else np.nan,
                "observation_coverage_percent_in_common_window": candidate["coverage_percent"] if candidate else np.nan,
                "rank_highest_median_price": ranks.get(market, {}).get("median_price_high"),
                "rank_lowest_median_price": ranks.get(market, {}).get("median_price_low"),
                "rank_highest_volatility_by_consecutive_change_std_dev": ranks.get(market, {}).get("std_dev_change"),
                "rank_most_consistent_by_median_abs_change": ranks.get(market, {}).get("median_abs_pct_change"),
                "rank_highest_observation_coverage": ranks.get(market, {}).get("coverage_percent"),
                "rank_scope": "within exact variety and common calendar window; descriptive only",
            })
    return pd.DataFrame(rows)


def market_and_variety_summaries(series_summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    market_rows = []
    for market, group in series_summary.groupby("market_exact", sort=True):
        market_rows.append({
            "market_exact": market,
            "qualified_variety_series": int(len(group)),
            "exact_varieties": "; ".join(sorted(group.variety_exact.astype(str).unique())),
            "observations_across_exact_series": int(group.observations.sum()),
            "earliest_series_start": group.first_observation_date.min(),
            "latest_series_end": group.latest_observation_date.max(),
            "price_statistics_pooled_across_varieties": False,
        })
    variety_rows = []
    for variety, group in series_summary.groupby("variety_exact", sort=True):
        variety_rows.append({
            "variety_exact": variety,
            "exact_market_series": int(len(group)),
            "exact_market_count": int(group.market_exact.nunique()),
            "observations_across_exact_markets": int(group.observations.sum()),
            "earliest_series_start": group.first_observation_date.min(),
            "latest_series_end": group.latest_observation_date.max(),
            "median_of_exact_market_medians_inr_per_quintal": float(group.median_modal_price_inr_per_quintal.median()),
            "range_of_exact_market_medians_inr_per_quintal": float(group.median_modal_price_inr_per_quintal.max() - group.median_modal_price_inr_per_quintal.min()),
            "summary_semantics": "distribution across separately analyzed exact market series; observations are not merged",
        })
    return pd.DataFrame(market_rows), pd.DataFrame(variety_rows)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _with_metadata(frame: pd.DataFrame, analysis_date: str) -> pd.DataFrame:
    result = frame.copy()
    result["source_dataset"] = SOURCE_NAME
    result["analysis_date"] = analysis_date
    return result


def _write_csv(frame: pd.DataFrame, path: Path, analysis_date: str) -> None:
    _with_metadata(frame, analysis_date).to_csv(path, index=False)


def _make_visualizations(
    data: pd.DataFrame, monthly: pd.DataFrame, comparisons: pd.DataFrame,
    volatility: pd.DataFrame, coverage: pd.DataFrame, output_dir: Path,
    analysis_date: str,
) -> list[str]:
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cropwise-mplconfig"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    image_dir = output_dir / "visualizations"
    image_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    # Historical lines in independent panels avoid hiding smaller price scales.
    grouped = list(data.groupby(SERIES_KEYS, sort=True))
    cols = 4
    rows = int(np.ceil(len(grouped) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(18, max(3.0 * rows, 8)), squeeze=False)
    for ax, ((market, variety), group) in zip(axes.flat, grouped):
        group = group.sort_values("_date")
        segment = group._date.diff().dt.days.ne(1).cumsum()
        for _, observed_run in group.groupby(segment, sort=True):
            if len(observed_run) > 1:
                ax.plot(observed_run._date, observed_run.modal_price, linewidth=0.7, color="#176b87")
        ax.scatter(group._date, group.modal_price, s=5, color="#176b87", alpha=0.75)
        ax.set_title(f"{market} | {variety}\nn={len(group)}; {group._date.iloc[0].date()} to {group._date.iloc[-1].date()}", fontsize=7)
        ax.set_ylabel("INR/quintal", fontsize=7)
        ax.tick_params(axis="both", labelsize=6)
        ax.grid(alpha=0.2)
    for ax in axes.flat[len(grouped):]:
        ax.remove()
    fig.suptitle(f"Nadia onion historical modal prices — {analysis_date}\n{SOURCE_NAME}; INR/quintal; exact series, conflicts excluded; not forecasts", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = image_dir / "historical_price_trends.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    files.append(str(path.relative_to(output_dir)))

    # Monthly median comparisons keep one panel per exact variety.
    varieties = sorted(monthly.variety_exact.unique()) if len(monthly) else []
    fig, axes = plt.subplots(max(1, len(varieties)), 1, figsize=(14, max(4, 2.8 * len(varieties))), squeeze=False)
    for ax, variety in zip(axes.flat, varieties):
        subset = monthly.loc[monthly.variety_exact.eq(variety)]
        for market, group in subset.groupby("market_exact", sort=True):
            group = group.copy()
            group.index = pd.PeriodIndex(group.year_month, freq="M")
            periods = pd.period_range(group.index.min(), group.index.max(), freq="M")
            observed_start, observed_end = str(group.year_month.min()), str(group.year_month.max())
            group = group.reindex(periods)
            x = periods.to_timestamp()
            label = f"{market} (n={int(group.observations.sum())}; {observed_start} to {observed_end})"
            ax.plot(x, group.median_modal_price_inr_per_quintal, marker=".", linewidth=0.8, label=label)
        ax.set_title(f"Exact variety: {variety}", fontsize=9)
        ax.set_ylabel("Median INR/quintal", fontsize=8)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=6, ncol=3)
    fig.suptitle(f"Calendar-month modal-price medians — {analysis_date}\n{SOURCE_NAME}; INR/quintal; market series kept separate; missing months are not filled", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = image_dir / "monthly_median_market_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    files.append(str(path.relative_to(output_dir)))

    labels = [
        f"{market} | {variety} (n={len(group)}; {group._date.min().date()} to {group._date.max().date()})"
        for (market, variety), group in grouped
    ]
    price_arrays = [g.sort_values("_date").modal_price.to_numpy(dtype=float) for _, g in grouped]
    fig, ax = plt.subplots(figsize=(15, 10))
    ax.boxplot(price_arrays, orientation="horizontal", showfliers=False, tick_labels=labels)
    ax.set_xlabel("Modal price (INR per quintal)")
    ax.set_title(f"Historical price distributions — {analysis_date}\n{SOURCE_NAME}; INR/quintal; exact market/variety series; boxplot whiskers exclude plotted fliers")
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    path = image_dir / "price_distributions.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    files.append(str(path.relative_to(output_dir)))

    # Pairwise matched-date comparison distributions only for adequate overlap.
    eligible_pairs = comparisons.loc[comparisons.comparison_eligible_for_descriptive_ranking.astype(bool)] if len(comparisons) else comparisons
    if len(eligible_pairs):
        # Comparison plot uses report-level signed median price differences.
        chart_rows = eligible_pairs.sort_values(["variety_exact", "market_a_exact", "market_b_exact"])
        vals = chart_rows.median_price_a_minus_b_inr_per_quintal.to_numpy(dtype=float)
        text_labels = [f"{r.variety_exact}: {r.market_a_exact} − {r.market_b_exact} (n={r.matched_dates}; {r.matched_start_date} to {r.matched_end_date})" for r in chart_rows.itertuples()]
        fig, ax = plt.subplots(figsize=(14, max(4, 0.38 * len(vals))))
        positions = np.arange(len(vals))
        ax.barh(positions, vals, color=np.where(vals < 0, "#c8553d", "#176b87"))
        ax.scatter(vals, positions, marker="|", s=70, color="#202020", zorder=3)
        ax.axvline(0, color="black", linewidth=0.7)
        ax.set_yticks(positions, text_labels, fontsize=7)
        ax.set_xlabel("Median matched-date price A − B (INR per quintal)")
        ax.set_title(f"Market comparisons on exact matched dates — {analysis_date}\n{SOURCE_NAME}; INR/quintal; at least 12 matched dates over 90 days; descriptive only")
        ax.grid(axis="x", alpha=0.2)
        fig.tight_layout()
    else:
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.text(0.5, 0.5, "No exact market pair met the matched-date comparison threshold", ha="center", va="center")
        ax.set_axis_off()
        ax.set_title(f"Matched-date market comparisons — {analysis_date}\n{SOURCE_NAME}; INR/quintal")
        fig.tight_layout()
    path = image_dir / "matched_market_comparisons.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    files.append(str(path.relative_to(output_dir)))

    # Observation-level volatility and reporting coverage are separate charts.
    vol = volatility.sort_values("median_absolute_percent_change_between_observations", na_position="first")
    vol_labels = [f"{r.market_exact} | {r.variety_exact} (n={r.observations}; {r.first_observation_date} to {r.latest_observation_date})" for r in vol.itertuples()]
    fig, ax = plt.subplots(figsize=(13, max(5, 0.28 * len(vol))))
    ax.barh(vol_labels, vol.median_absolute_percent_change_between_observations, color="#d89b32")
    ax.set_xlabel("Median absolute percent change between consecutive observations (%)")
    ax.set_title(f"Observed price-change volatility — {analysis_date}\n{SOURCE_NAME}; INR/quintal; intervals may span multiple calendar days; no annualization")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    path = image_dir / "price_volatility.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    files.append(str(path.relative_to(output_dir)))

    cov = coverage.sort_values("observations")
    cov_labels = [f"{r.market_exact} | {r.variety_exact} (n={r.observations}; {r.first_observation_date} to {r.latest_observation_date})" for r in cov.itertuples()]
    fig, ax = plt.subplots(figsize=(13, max(5, 0.28 * len(cov))))
    ax.barh(cov_labels, cov.observations, color="#4b8b61")
    ax.set_xlabel("Conflict-free observations")
    ax.set_title(f"Observation counts by exact market/variety series — {analysis_date}\n{SOURCE_NAME}; gaps mean unobserved dates, not zero or closure")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    path = image_dir / "observation_coverage.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    files.append(str(path.relative_to(output_dir)))
    return files


def run_analysis(
    pilot_dir: Path = PILOT_DIR, output_dir: Path = OUTPUT_DIR,
    *, analysis_date: str | None = None, make_plots: bool = True,
) -> dict[str, Any]:
    pilot_dir, output_dir = Path(pilot_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    analysis_day = analysis_date or date.today().isoformat()
    source_path = pilot_dir / SOURCE_NAME
    readiness_path = pilot_dir / READINESS_NAME
    conflicts_path = pilot_dir / CONFLICTS_NAME
    source_raw = pd.read_csv(source_path, dtype=str, keep_default_na=False)
    readiness = pd.read_csv(readiness_path, dtype=str, keep_default_na=False)
    conflicts = pd.read_csv(conflicts_path, dtype=str, keep_default_na=False)
    data, audit = prepare_observations(source_raw, readiness, conflicts)
    (series_summary, changes, volatility, coverage), gaps, repeated = summarize_series(data)
    monthly, yearly, month_of_year, seasonal = period_summaries(data)
    comparisons, matched_dates = market_comparisons(data)
    rankings = historical_rankings(data)
    markets, varieties = market_and_variety_summaries(series_summary)
    frames = {
        "market_series_summary.csv": series_summary,
        "market_summary.csv": markets,
        "variety_summary.csv": varieties,
        "monthly_price_summary.csv": monthly,
        "yearly_price_summary.csv": yearly,
        "price_changes.csv": changes,
        "market_comparisons.csv": comparisons,
        "matched_market_dates.csv": matched_dates,
        "volatility_report.csv": volatility,
        "observation_coverage.csv": coverage,
        "missing_observation_intervals.csv": gaps,
        "historical_rankings.csv": rankings,
        "seasonal_patterns.csv": seasonal,
        "month_of_year_patterns.csv": month_of_year,
        "repeated_price_levels.csv": repeated,
    }
    for name, frame in frames.items():
        _write_csv(frame, output_dir / name, analysis_day)

    plots = _make_visualizations(data, monthly, comparisons, volatility, coverage, output_dir, analysis_day) if make_plots else []
    eligible_ranks = rankings.loc[rankings.ranking_eligible.astype(bool)] if len(rankings) else rankings
    selected_count = int(data.groupby(SERIES_KEYS).ngroups)
    summary = {
        "analysis_date": analysis_day,
        "source_dataset": SOURCE_NAME,
        "source_dataset_sha256": _hash_file(source_path),
        "qualification_dataset": READINESS_NAME,
        "qualification_dataset_sha256": _hash_file(readiness_path),
        "conflict_dataset": CONFLICTS_NAME,
        "conflict_dataset_sha256": _hash_file(conflicts_path),
        "currency": "INR",
        "price_unit": "per quintal, per source schema",
        "crop": "Onion",
        "district": "Nadia",
        "selected_series": selected_count,
        "markets": int(data.market_exact.nunique()),
        "varieties": int(data.variety_exact.nunique()),
        "first_observation_date": data._date.min().date().isoformat(),
        "latest_observation_date": data._date.max().date().isoformat(),
        "observations_analyzed": len(data),
        "matched_market_comparisons": int(len(comparisons)),
        "matched_comparisons_meeting_ranking_threshold": int(comparisons.comparison_eligible_for_descriptive_ranking.astype(bool).sum()) if len(comparisons) else 0,
        "series_with_supported_month_of_year_pattern": int(seasonal.seasonal_pattern_supported.astype(bool).sum()) if len(seasonal) else 0,
        "ranking_eligible_series": int(len(eligible_ranks)),
        "audit": audit,
        "visualizations": plots,
        "interpretation_boundaries": [
            "Historical charts and summaries are not forecasts.",
            "Market and variety labels remain exact; no APMC/non-APMC aliasing or variety aggregation is performed.",
            "Conflicted market/date/variety keys are excluded; every original conflict variant remains in the source conflict file.",
            "Price changes compare consecutive valid observations and include elapsed calendar days; no missing date is interpolated.",
            "Arrivals and weather are excluded from this price-only analysis.",
        ],
    }
    (output_dir / "research_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    _write_markdown_summary(summary, series_summary, rankings, seasonal, comparisons, coverage, monthly, yearly, output_dir / "research_summary.md")
    manifest = {
        "analysis_date": analysis_day,
        "source_dataset": SOURCE_NAME,
        "source_sha256": summary["source_dataset_sha256"],
        "qualification_dataset": READINESS_NAME,
        "qualification_sha256": summary["qualification_dataset_sha256"],
        "conflict_dataset": CONFLICTS_NAME,
        "conflict_sha256": summary["conflict_dataset_sha256"],
        "selected_observation_rows": len(data),
        "selected_exact_series": selected_count,
        "outputs": sorted(set(list(frames) + ["month_of_year_patterns.csv", "research_summary.json", "research_summary.md"] + plots)),
        "methodology_version": "nadia-market-intelligence-v1.0",
    }
    (output_dir / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def _write_markdown_summary(
    summary: dict[str, Any], series: pd.DataFrame, rankings: pd.DataFrame,
    seasonal: pd.DataFrame, comparisons: pd.DataFrame, coverage: pd.DataFrame,
    monthly: pd.DataFrame, yearly: pd.DataFrame,
    path: Path,
) -> None:
    eligible = rankings.loc[rankings.ranking_eligible.astype(bool)] if len(rankings) else rankings
    highest_median = eligible.loc[eligible.rank_highest_median_price.eq(1)].sort_values("variety_exact") if len(eligible) else eligible
    lowest_median = eligible.loc[eligible.rank_lowest_median_price.eq(1)].sort_values("variety_exact") if len(eligible) else eligible
    top_volatility = eligible.loc[eligible.rank_highest_volatility_by_consecutive_change_std_dev.eq(1)].sort_values("variety_exact") if len(eligible) else eligible
    lowest_consistency = eligible.loc[eligible.rank_most_consistent_by_median_abs_change.eq(1)].sort_values("variety_exact") if len(eligible) else eligible
    highest_coverage = eligible.loc[eligible.rank_highest_observation_coverage.eq(1)].sort_values("variety_exact") if len(eligible) else eligible
    eligible_pairs = comparisons.loc[comparisons.comparison_eligible_for_descriptive_ranking.astype(bool)] if len(comparisons) else comparisons
    largest_pair_gaps = []
    for variety, group in eligible_pairs.groupby("variety_exact", sort=True) if len(eligible_pairs) else []:
        largest_pair_gaps.append(group.loc[group.median_price_a_minus_b_inr_per_quintal.abs().idxmax()])
    month_names = {1:"Jan", 2:"Feb", 3:"Mar", 4:"Apr", 5:"May", 6:"Jun", 7:"Jul", 8:"Aug", 9:"Sep", 10:"Oct", 11:"Nov", 12:"Dec"}
    lines = [
        "# Nadia onion market intelligence (historical research)", "",
        f"Analysis date: **{summary['analysis_date']}**  ",
        f"Source dataset: `{summary['source_dataset']}` (SHA-256 `{summary['source_dataset_sha256']}`)  ",
        f"Qualified series analyzed: **{summary['selected_series']}** across **{summary['markets']} exact market labels** and **{summary['varieties']} exact varieties**.  ",
        f"Conflict-free observations: **{summary['observations_analyzed']}**, from **{summary['first_observation_date']}** to **{summary['latest_observation_date']}**.", "",
        "All modal prices are reported in INR per quintal. Summaries preserve exact market and variety labels. The existing qualification file selects only series approved for historical visualization; conflicted date/market/variety keys and invalid price triplets are excluded.", "",
        "## Historical summary", "",
        "See `market_series_summary.csv` for each exact series. Means and medians describe observed records; they are not daily averages and are sensitive to the observed reporting cadence.", "",
        "## Same-variety market comparisons", "",
        f"Computed **{summary['matched_market_comparisons']}** exact-market pairs with at least one matched observation date; **{summary['matched_comparisons_meeting_ranking_threshold']}** have at least 12 matched dates over 90 or more calendar days. For each variety, the largest absolute median gap among eligible exact-date pairs was:", "",
    ]
    if largest_pair_gaps:
        lines.extend([f"- {r.variety_exact}: {r.market_a_exact} minus {r.market_b_exact} = INR {r.median_price_a_minus_b_inr_per_quintal:.2f}/quintal on {r.matched_dates} matched dates ({r.matched_start_date} to {r.matched_end_date})." for r in largest_pair_gaps])
    else:
        lines.append("- No market pair met the same-variety matched-date threshold.")
    lines += [
        "", "`market_comparisons.csv` reports all matched-date differences and counts. A lower historical price does not establish the best market to buy from.", "",
        "## Comparable-period rankings", "",
        f"**{summary['ranking_eligible_series']}** series meet the common-window ranking criteria. Rankings are only within the same exact variety and its common calendar window, and are not market recommendations.", "",
        "### Highest median modal price within each comparable variety cohort", "",
    ]
    if len(highest_median):
        lines.extend([f"- {r.variety_exact}: {r.market_exact}, INR {r.median_modal_price_inr_per_quintal:.2f}/quintal, n={r.common_window_observations}, {r.common_window_start} to {r.common_window_end}." for r in highest_median.itertuples()])
    else:
        lines.append("- No exact variety group had at least two markets meeting the common-window thresholds.")
    lines += ["", "### Lowest median modal price within each comparable variety cohort", ""]
    if len(lowest_median):
        lines.extend([f"- {r.variety_exact}: {r.market_exact}, INR {r.median_modal_price_inr_per_quintal:.2f}/quintal, n={r.common_window_observations}, {r.common_window_start} to {r.common_window_end}." for r in lowest_median.itertuples()])
    else:
        lines.append("- No comparable-period median-price rankings were eligible.")
    lines += ["", "## Volatility and consistency", "", "Volatility uses unannualized changes between consecutive observations. The interval can span multiple calendar days, so these values are not daily volatility estimates.", "", "Highest volatility among comparable-window eligible series (standard deviation of consecutive-observation price changes):", ""]
    if len(top_volatility):
        lines.extend([f"- {r.variety_exact}: {r.market_exact}, change standard deviation INR {r.std_dev_consecutive_observation_change_inr_per_quintal:.2f}/quintal, n={r.common_window_observations}, {r.common_window_start} to {r.common_window_end}." for r in top_volatility.itertuples()])
    else:
        lines.append("- No comparable-window volatility ranking was eligible.")
    lines += ["", "Lowest median absolute change among comparable-window eligible series:", ""]
    if len(lowest_consistency):
        lines.extend([f"- {r.variety_exact}: {r.market_exact}, median absolute change {r.median_absolute_percent_change_between_observations:.2f}% between observations, n={r.common_window_observations}." for r in lowest_consistency.itertuples()])
    else:
        lines.append("- No comparable-window consistency ranking was eligible.")
    lines += ["", "Highest observation coverage in each comparable cohort:", ""]
    if len(highest_coverage):
        lines.extend([f"- {r.variety_exact}: {r.market_exact}, {r.observation_coverage_percent_in_common_window:.2f}% of common-window calendar dates observed, n={r.common_window_observations}." for r in highest_coverage.itertuples()])
    else:
        lines.append("- No comparable-window coverage ranking was eligible.")
    supported_count = int(seasonal.seasonal_pattern_supported.astype(bool).sum()) if len(seasonal) else 0
    lines += ["", "## Monthly, yearly and seasonal patterns", "", f"Monthly summaries contain {len(monthly)} observed exact-series/calendar-month rows; yearly summaries contain {len(yearly)} observed exact-series/calendar-year rows. Missing periods are omitted, never filled. **{supported_count}** exact series have all 12 calendar months supported by at least three distinct year-month periods across three or more years. Their historical month-of-year median ranges were:", ""]
    if supported_count:
        for r in seasonal.loc[seasonal.seasonal_pattern_supported.astype(bool)].sort_values(SERIES_KEYS).itertuples():
            low, high = month_names[int(r.monthly_median_low_month)], month_names[int(r.monthly_median_high_month)]
            lines.append(f"- {r.market_exact} | {r.variety_exact}: lowest median in {low}, highest in {high}, range INR {r.monthly_median_range_inr_per_quintal:.2f}/quintal.")
    else:
        lines.append("- No exact series met the repeated month-of-year support threshold.")
    lines += ["", "These are observed historical patterns only and do not establish causes or guarantee recurrence.", "", "## Coverage and gaps", "", f"Across the analyzed exact series, the largest inside-series missing-date count is **{int(coverage.missing_calendar_dates_inside_span.max())}**. Missing dates mean no observation in this dataset; they are not unchanged prices, zero prices, or proof a market was closed. See `observation_coverage.csv` and `missing_observation_intervals.csv`.", "", "## Arrivals and weather", "", "This analysis uses prices only. CEDA arrivals remain descriptive-only with unknown units and unavailable publication timestamps. No arrival values or weather data were used.", "", "## Visualizations", "", "See `visualizations/` for historical price trends, monthly median comparisons, price distributions, matched-date comparisons, volatility, and observation counts. All figures are historical research charts, not forecasts.", "", "## Reproducibility and limitations", "", "Rebuild with `./.venv/bin/python -m ml_engine.agriculture.nadia_market_intelligence`. Input hashes and output list are recorded in `analysis_manifest.json`. Different series have uneven reporting windows and gaps; market prices are not adjusted for transport, quality outside the source grade field, transaction size, or market access. No causal or future-price claim is made.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, default=PILOT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--no-plots", action="store_true", help="Generate tables/reports without PNG figures")
    args = parser.parse_args()
    summary = run_analysis(args.pilot_dir, args.output_dir, make_plots=not args.no_plots)
    print(json.dumps({k: summary[k] for k in (
        "analysis_date", "selected_series", "markets", "varieties", "observations_analyzed",
        "first_observation_date", "latest_observation_date", "audit", "visualizations",
    )}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
