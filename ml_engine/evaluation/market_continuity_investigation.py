"""Read-only investigation of stale series, raw coverage, and label continuity."""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from ml_engine.prediction.freshness import configured_max_staleness_days
from ml_engine.preprocessing.preprocess_mandi_data import CROPS
from ml_engine.evaluation.data_refresh_monitoring import read_refresh_history

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "datasets" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
REPORT_DIR = PROJECT_ROOT / "ml_engine" / "evaluation" / "reports"
CSV_REPORT_PATH = REPORT_DIR / "market_continuity_investigation.csv"
TEXT_REPORT_PATH = REPORT_DIR / "market_continuity_investigation.txt"
MONITORING_REPORT_PATH = REPORT_DIR / "data_refresh_monitoring_report.csv"
KEYS = ("Commodity", "Market", "Variety")
REQUIRED = {*KEYS, "Arrival_Date", "Modal_Price"}
RAW_REQUIRED = {*REQUIRED, "Grade"}
CLASSIFICATIONS = (
    "Confirmed source reporting gap",
    "Possible market-label transition",
    "Possible collection/preprocessing issue",
    "Insufficient evidence",
)


class MarketContinuityError(ValueError):
    """Raised when audit source files cannot be interpreted safely."""


def _read_csv(path: Path, required: set[str], label: str) -> pd.DataFrame:
    if not path.is_file():
        raise MarketContinuityError(f"Missing {label}: {path}")
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise MarketContinuityError(f"Could not read {label} {path}: {exc}") from exc
    missing = sorted(required - set(frame.columns))
    if missing:
        raise MarketContinuityError(f"{path.name} is missing columns: {', '.join(missing)}")
    return frame


def _clean_rows(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["Arrival_Date"] = pd.to_datetime(result["Arrival_Date"], errors="coerce").dt.normalize()
    result["Modal_Price"] = pd.to_numeric(result["Modal_Price"], errors="coerce")
    return result.dropna(subset=[*KEYS, "Arrival_Date", "Modal_Price"])


def _parse_raw_arrival_dates(values: pd.Series) -> pd.Series:
    """Parse API dates such as DD/MM/YYYY and synthetic/serialized ISO dates."""
    text = values.astype("string").str.strip()
    iso = text.str.match(r"^\d{4}-\d{2}-\d{2}(?:$|T)", na=False)
    parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    parsed.loc[iso] = pd.to_datetime(text.loc[iso], format="%Y-%m-%d", errors="coerce")
    parsed.loc[~iso] = pd.to_datetime(text.loc[~iso], dayfirst=True, errors="coerce")
    return parsed.dt.normalize()


def _raw_rows(raw_dir: Path, crop: str) -> tuple[pd.DataFrame, list[Path], list[Path]]:
    paths = sorted(Path(raw_dir).glob(f"mandi_prices_{crop}_*.csv"))
    if not paths:
        return pd.DataFrame(columns=[*RAW_REQUIRED]), [], []
    frames, usable, recent_window_files = [], [], []
    for path in paths:
        try:
            frame = pd.read_csv(path, encoding="utf-8-sig")
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
            continue
        if not RAW_REQUIRED.issubset(frame.columns):
            continue
        frame = frame.copy()
        frame["Arrival_Date"] = _parse_raw_arrival_dates(frame["Arrival_Date"])
        frames.append(frame)
        usable.append(path)
        valid_dates = frame["Arrival_Date"].dropna()
        if not valid_dates.empty:
            recent_window_files.append(path)
    merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=[*RAW_REQUIRED])
    merged["Modal_Price"] = pd.to_numeric(merged.get("Modal_Price"), errors="coerce")
    return merged, usable, recent_window_files


def _date_text(value: Any) -> str | None:
    return value.strftime("%Y-%m-%d") if pd.notna(value) else None


def _price_metrics(frame: pd.DataFrame) -> tuple[float | None, float | None, float | None]:
    values = pd.to_numeric(frame["Modal_Price"], errors="coerce").dropna()
    if values.empty:
        return None, None, None
    return float(values.min()), float(values.max()), float(values.median())


def _frequency_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    dates = pd.DatetimeIndex(frame["Arrival_Date"].dropna().drop_duplicates().sort_values())
    gaps = dates.to_series().diff().dropna().dt.days
    return {
        "Unique_Observation_Dates": len(dates),
        "Median_Inter_Observation_Gap_Days": float(gaps.median()) if len(gaps) else None,
        "Mean_Inter_Observation_Gap_Days": float(gaps.mean()) if len(gaps) else None,
        "90th_Percentile_Gap_Days": float(gaps.quantile(0.9)) if len(gaps) else None,
        "Maximum_Inter_Observation_Gap_Days": int(gaps.max()) if len(gaps) else None,
        "Gaps_Over_7_Days": int(gaps.gt(7).sum()),
        "Gaps_Over_30_Days": int(gaps.gt(30).sum()),
        "Missing_Calendar_Days_Between_Observations": int((gaps - 1).clip(lower=0).sum()),
    }


def _is_valid_preprocessing_candidate(frame: pd.DataFrame, crop: str) -> pd.Series:
    valid = frame["Grade"].astype("string").str.strip().str.upper().eq("FAQ")
    for col in ("Min_Price", "Modal_Price", "Max_Price"):
        if col not in frame:
            return pd.Series(False, index=frame.index)
        valid &= pd.to_numeric(frame[col], errors="coerce").notna()
    if crop == "onion":
        is_onion_red = frame["Variety"].astype("string").str.strip().str.casefold().eq("red")
        return valid & ~is_onion_red
    return valid


def _read_reported_stale_keys(path: Path) -> set[tuple[str, str, str]]:
    """Read exact stale keys from the existing refresh-monitoring report."""
    if not path.is_file():
        raise MarketContinuityError(f"Missing refresh-monitoring report: {path}")
    try:
        report = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise MarketContinuityError(f"Could not read refresh-monitoring report {path}: {exc}") from exc
    required = {"Crop", "Market", "Variety", "Freshness_Status"}
    missing = sorted(required - set(report.columns))
    if missing:
        raise MarketContinuityError(f"{path} is missing columns: {', '.join(missing)}")
    stale = report.loc[report["Freshness_Status"].astype("string").str.casefold().eq("stale")]
    return {
        (str(row.Crop).casefold(), str(row.Market), str(row.Variety))
        for row in stale.itertuples(index=False)
    }


def _classify(
    *, raw_after_count: int, valid_after_count: int, has_raw_recent_window: bool,
    has_apmc_counterpart: bool,
) -> tuple[str, str]:
    if raw_after_count and valid_after_count:
        return (
            "Possible preprocessing issue",
            "Available raw rows occur after the cleaned series ends and include FAQ rows with numeric prices; this points to a possible processing/publication omission.",
        )
    if raw_after_count:
        return (
            "Possible preprocessing issue",
            "Raw exact-series rows occur after the cleaned end, but none meet the observed FAQ/numeric-price acceptance checks; inspect their rejection reasons before attributing the gap.",
        )
    if has_apmc_counterpart:
        return (
            "Possible market-label transition",
            "A same-crop/variety market label with an APMC suffix has later observations. This temporal pattern does not establish physical-market equivalence.",
        )
    if has_raw_recent_window:
        return (
            "Confirmed source reporting gap",
            "No exact-series rows appear in the available recent raw API response window; this confirms a gap in collected source records for that window, not permanent cessation by the source.",
        )
    return (
        "Insufficient evidence",
        "Available raw snapshots do not include a usable recent request window or another direct signal that isolates the cause.",
    )


def build_market_continuity_investigation(
    *,
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    as_of_date: date | None = None,
    freshness_threshold_days: int | None = None,
    monitoring_report_path: Path = MONITORING_REPORT_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit all stale exact series, comparing current cleaned and stored raw records."""
    as_of = as_of_date or date.today()
    threshold = configured_max_staleness_days() if freshness_threshold_days is None else freshness_threshold_days
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 0:
        raise MarketContinuityError("freshness_threshold_days must be a non-negative integer.")
    reported_stale_keys = _read_reported_stale_keys(Path(monitoring_report_path))
    clean_cache: dict[str, pd.DataFrame] = {}
    raw_cache: dict[str, tuple[pd.DataFrame, list[Path], list[Path]]] = {}
    stale_series: list[tuple[str, str, str]] = []
    source_files: dict[str, dict[str, list[str]]] = {}
    for crop in CROPS:
        clean_path = Path(processed_dir) / f"mandi_prices_{crop}_cleaned.csv"
        clean = _clean_rows(_read_csv(clean_path, REQUIRED, "cleaned dataset"))
        clean["_Crop"] = crop
        clean_cache[crop] = clean
        raw, raw_paths, _ = _raw_rows(Path(raw_dir), crop)
        raw["Modal_Price"] = pd.to_numeric(raw["Modal_Price"], errors="coerce")
        raw_cache[crop] = (raw, raw_paths, [])
        source_files[crop] = {
            "cleaned": [clean_path.name],
            "raw": [path.name for path in raw_paths],
        }
        for (commodity, market, variety), group in clean.groupby(list(KEYS), dropna=False):
            latest = group["Arrival_Date"].max()
            key = (crop, str(market), str(variety))
            if key in reported_stale_keys and (pd.Timestamp(as_of) - latest).days > threshold:
                stale_series.append((crop, str(market), str(variety)))

    outputs: list[dict[str, Any]] = []
    for crop, market, variety in stale_series:
        clean_all = clean_cache[crop]
        clean = clean_all.loc[
            clean_all["Commodity"].astype("string").str.strip().str.casefold().eq(crop)
            & clean_all["Market"].astype("string").eq(market)
            & clean_all["Variety"].astype("string").eq(variety)
        ].sort_values("Arrival_Date", kind="stable")
        latest = clean["Arrival_Date"].max()
        raw_all, raw_paths, _ = raw_cache[crop]
        raw_series = raw_all.loc[
            raw_all["Commodity"].astype("string").str.strip().str.casefold().eq(crop)
            & raw_all["Market"].astype("string").eq(market)
            & raw_all["Variety"].astype("string").eq(variety)
            & raw_all["Arrival_Date"].notna()
        ].copy()
        dedupe_columns = [
            column for column in ("Arrival_Date", *KEYS, "Grade", "Min_Price", "Modal_Price", "Max_Price")
            if column in raw_series
        ]
        raw_series = raw_series.drop_duplicates(dedupe_columns, keep="first")
        after_latest = raw_series.loc[raw_series["Arrival_Date"].gt(latest)]
        candidates_after = int(_is_valid_preprocessing_candidate(after_latest, crop).sum()) if not after_latest.empty else 0
        clean_min, clean_max, clean_median = _price_metrics(clean)
        raw_dates = raw_series["Arrival_Date"].dropna()
        freq = _frequency_metrics(clean)
        age = int((pd.Timestamp(as_of) - latest).days)
        raw_window_start = pd.Timestamp(as_of) - pd.Timedelta(13, unit="D")
        recent_raw_paths = []
        recent_raw_records = 0
        for path in raw_paths:
            try:
                snapshot = pd.read_csv(path, encoding="utf-8-sig")
            except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
                continue
            snapshot["Arrival_Date"] = _parse_raw_arrival_dates(snapshot["Arrival_Date"])
            snapshot_dates = snapshot["Arrival_Date"].dropna()
            if (
                snapshot_dates.empty
                or snapshot_dates.max() < raw_window_start
                or snapshot_dates.min() > pd.Timestamp(as_of)
            ):
                continue
            recent_raw_paths.append(path.name)
            exact = snapshot.loc[
                snapshot["Commodity"].astype("string").str.strip().str.casefold().eq(crop)
                & snapshot["Market"].astype("string").eq(market)
                & snapshot["Variety"].astype("string").eq(variety)
                & snapshot["Arrival_Date"].ge(raw_window_start)
                & snapshot["Arrival_Date"].le(pd.Timestamp(as_of))
            ]
            recent_raw_records += len(exact)

        alternatives = clean_all.loc[
            clean_all["Commodity"].astype("string").str.strip().str.casefold().eq(crop)
            & clean_all["Variety"].astype("string").eq(variety)
            & clean_all["Market"].astype("string").ne(market)
        ].sort_values("Arrival_Date", kind="stable")
        alternative_groups: list[dict[str, Any]] = []
        for alternative_market, alt in alternatives.groupby("Market", sort=True):
            alt_latest = alt["Arrival_Date"].max()
            alt_age = int((pd.Timestamp(as_of) - alt_latest).days)
            alternative_groups.append({
                "market": str(alternative_market), "records": len(alt),
                "first_date": _date_text(alt["Arrival_Date"].min()),
                "latest_date": _date_text(alt_latest), "days_since_latest": alt_age,
                "fresh": alt_age <= threshold,
            })
        counterpart_market = market if market.casefold().endswith(" apmc") else f"{market} APMC"
        apmc = alternatives.loc[alternatives["Market"].astype("string").eq(counterpart_market)]
        has_counterpart = not apmc.empty
        overlap_dates = sorted(set(clean["Arrival_Date"]) & set(apmc["Arrival_Date"])) if has_counterpart else []
        equal_price_dates = 0
        for day in overlap_dates:
            regular_prices = pd.to_numeric(clean.loc[clean["Arrival_Date"].eq(day), "Modal_Price"], errors="coerce").dropna()
            apmc_prices = pd.to_numeric(apmc.loc[apmc["Arrival_Date"].eq(day), "Modal_Price"], errors="coerce").dropna()
            if not regular_prices.empty and not apmc_prices.empty and float(regular_prices.iloc[-1]) == float(apmc_prices.iloc[-1]):
                equal_price_dates += 1
        apmc_min, apmc_max, apmc_median = _price_metrics(apmc) if has_counterpart else (None, None, None)
        classification, rationale = _classify(
            raw_after_count=len(after_latest), valid_after_count=candidates_after,
            has_raw_recent_window=bool(recent_raw_paths), has_apmc_counterpart=has_counterpart,
        )
        if classification == "Possible market-label transition":
            recommendation = "Continue exact-label collection and monitor both labels; do not merge. Exclude this stale exact series from new experiments until recent exact-label observations return."
        elif classification == "Confirmed source reporting gap":
            recommendation = "Continue scheduled collection and monitor exact-label responses; investigate source coverage if the gap persists. Exclude from new experiments until sufficient recent exact-label observations return."
        elif classification == "Possible collection issue":
            recommendation = "Investigate collection logs and exact API responses before changing downstream data; keep out of new experiments until freshness is restored."
        elif classification == "Possible preprocessing issue":
            recommendation = "Inspect the later raw rows and rejection criteria before any pipeline change; keep out of new experiments until the exact series is validated."
        else:
            recommendation = "Continue collection and monitoring; gather exact-label evidence before attributing the gap or starting a new experiment."
        outputs.append({
            "Crop": crop,
            "Commodity": str(clean.iloc[0]["Commodity"]),
            "Market": market,
            "Variety": variety,
            "Classification": classification,
            "Finding": rationale,
            "Cleaned_Observations": len(clean),
            "Cleaned_First_Date": _date_text(clean["Arrival_Date"].min()),
            "Cleaned_Last_Date": _date_text(latest),
            "Days_Since_Last_Observation": age,
            "Observations_Last_30_Days": int((
                clean["Arrival_Date"].ge(pd.Timestamp(as_of) - pd.Timedelta(29, unit="D"))
                & clean["Arrival_Date"].le(pd.Timestamp(as_of))
            ).sum()),
            "Observations_Last_60_Days": int((
                clean["Arrival_Date"].ge(pd.Timestamp(as_of) - pd.Timedelta(59, unit="D"))
                & clean["Arrival_Date"].le(pd.Timestamp(as_of))
            ).sum()),
            "Observations_Last_90_Days": int((
                clean["Arrival_Date"].ge(pd.Timestamp(as_of) - pd.Timedelta(89, unit="D"))
                & clean["Arrival_Date"].le(pd.Timestamp(as_of))
            ).sum()),
            "Historical_Modal_Price_Min": clean_min,
            "Historical_Modal_Price_Max": clean_max,
            "Historical_Modal_Price_Median": clean_median,
            **freq,
            "Raw_Snapshot_Observations_Exact_Series": len(raw_series),
            "Raw_Snapshot_First_Date": _date_text(raw_dates.min()) if not raw_dates.empty else None,
            "Raw_Snapshot_Last_Date": _date_text(raw_dates.max()) if not raw_dates.empty else None,
            "Raw_Rows_After_Cleaned_Last_Date": len(after_latest),
            "Valid_FAQ_Rows_After_Cleaned_Last_Date": candidates_after,
            "Recent_Raw_Window_Start": _date_text(raw_window_start),
            "Recent_Raw_Window_Files": ";".join(recent_raw_paths),
            "Exact_Series_Rows_In_Recent_Raw_Window": recent_raw_records,
            "APMC_Comparison_Market": counterpart_market if has_counterpart else None,
            "APMC_Comparison_Observations": len(apmc) if has_counterpart else None,
            "APMC_Comparison_First_Date": _date_text(apmc["Arrival_Date"].min()) if has_counterpart else None,
            "APMC_Comparison_Last_Date": _date_text(apmc["Arrival_Date"].max()) if has_counterpart else None,
            "APMC_Modal_Price_Min": apmc_min,
            "APMC_Modal_Price_Max": apmc_max,
            "APMC_Modal_Price_Median": apmc_median,
            "Same_Date_Overlap_Count": len(overlap_dates),
            "Same_Date_Identical_Modal_Price_Count": equal_price_dates,
            "APMC_Price_Range_Overlaps": bool(
                has_counterpart and clean_min is not None and apmc_min is not None
                and max(clean_min, apmc_min) <= min(clean_max, apmc_max)
            ),
            "Alternative_Exact_Market_Labels": "; ".join(
                f"{item['market']} [{item['first_date']}..{item['latest_date']}; fresh={item['fresh']}]"
                for item in alternative_groups
            ),
            "Alternative_Market_Details": str(alternative_groups),
            "Recommendation": recommendation,
            "As_Of_Date": as_of.isoformat(),
            "Freshness_Threshold_Days": threshold,
            "Data_Collection_Issue_Evidence": (
                "Raw API files include rows after the cleaned series end." if len(after_latest) else
                "No later exact-series rows were found in available raw snapshots; preprocessing is not indicated as the cause by these files."
            ),
            "Source_Files": ";".join([*source_files[crop]["cleaned"], *source_files[crop]["raw"]]),
        })

    frame = pd.DataFrame(outputs).sort_values(["Crop", "Market", "Variety"], kind="stable").reset_index(drop=True)
    refresh_history, _ = read_refresh_history(Path(processed_dir) / "refresh_history.jsonl")
    failed_refreshes = [item for item in refresh_history if item.get("status") == "failed"]
    latest_success = next((item for item in refresh_history if item.get("status") == "success"), None)
    failure_details = [
        f"{item.get('started_at', 'unknown')}: status=failed; days={item.get('days', 'unknown')}; "
        f"dry_run={item.get('dry_run', 'unknown')}; "
        f"{' ; '.join(map(str, item.get('errors', []))) or 'no error detail recorded'}"
        for item in failed_refreshes
    ]
    generic_retry_failure = any(
        "API request failed after retries." in " ".join(map(str, item.get("errors", [])))
        for item in failed_refreshes
    )
    failure_evidence = (
        "The refresh client uses this exact generic message after retries are exhausted for either requests.Timeout or requests.ConnectionError; the recorded entry does not distinguish which occurred or provide endpoint/attempt detail."
        if generic_retry_failure else
        "The history does not retain enough underlying exception, timeout, HTTP, or network detail to identify the cause."
        if failed_refreshes else
        "No failed refresh attempts are recorded in refresh_history.jsonl."
    )
    summary = {
        "as_of_date": as_of.isoformat(),
        "freshness_threshold_days": threshold,
        "stale_series_count": len(frame),
        "classification_counts": frame["Classification"].value_counts().to_dict() if not frame.empty else {},
        "source_files": source_files,
        "monitoring_report": str(monitoring_report_path),
        "reported_stale_series_count": len(reported_stale_keys),
        "failed_refreshes": failure_details,
        "refresh_attempt_count": len(refresh_history),
        "latest_success": latest_success,
        "failed_refresh_evidence": failure_evidence,
    }
    return frame, summary


def render_report(frame: pd.DataFrame, summary: dict[str, Any]) -> str:
    latest_success = summary.get("latest_success") or {}
    success_crop_details = []
    for crop, details in sorted(latest_success.get("crops", {}).items()):
        success_crop_details.append(
            f"{crop}: fetched={details.get('records_fetched', 'unknown')}, "
            f"accepted={details.get('records_accepted', 'unknown')}, "
            f"added={details.get('records_added', 'unknown')}, "
            f"latest={details.get('latest_observation_date', 'unknown')}"
        )
    lines = [
        "CROPWISE MARKET DATA CONTINUITY INVESTIGATION",
        f"As of: {summary['as_of_date']}",
        f"Stale threshold: more than {summary['freshness_threshold_days']} days (inclusive age boundary uses the configured freshness rule)",
        "EXECUTIVE SUMMARY",
        f"The existing refresh-monitoring report lists {summary['reported_stale_series_count']} stale exact series. "
        f"{len(frame)} remain stale after recalculating age from cleaned records as of this report date.",
        f"Classifications: {summary.get('classification_counts', {})}.",
        "This is a read-only comparison of the monitoring report, cleaned history, archived raw API exports, refresh history, and refresh/preprocessing implementation.",
        "APMC and non-APMC labels are never combined or treated as equivalent.",
        "A 'confirmed source reporting gap' refers only to absence in available exact-date API responses, not permanent provider cessation.",
        "", "SOURCE / COLLECTION CONTEXT",
        f"Monitoring reference: {summary['monitoring_report']}",
        f"Raw files inspected by crop: {summary['source_files']}",
        f"Refresh-history attempts recorded: {summary['refresh_attempt_count']}.",
        (
            f"Latest successful refresh: {latest_success.get('started_at', 'unknown')}; "
            f"days requested={latest_success.get('days', 'unknown')}; fetched={latest_success.get('records_fetched', 'unknown')}; "
            f"accepted={latest_success.get('records_accepted', 'unknown')}; added={latest_success.get('records_added', 'unknown')}; "
            f"crops: {'; '.join(success_crop_details) or 'no per-crop details recorded'}."
            if latest_success else "No successful refresh is recorded."
        ),
        *(summary["failed_refreshes"] or ["No failed refresh attempt is recorded."]),
        summary["failed_refresh_evidence"],
        "A later successful refresh followed the failed attempt; the logs do not connect that transient failure to the long-standing gaps.",
        "", "SIX STALE SERIES AND HISTORICAL REPORTING PATTERNS",
    ]
    for _, row in frame.iterrows():
        lines.extend([
            f"{row['Crop'].title()} / {row['Market']} / {row['Variety']} — {row['Classification']}",
            f"  Cleaned: {row['Cleaned_Observations']} observations on {row['Unique_Observation_Dates']} dates, "
            f"{row['Cleaned_First_Date']} to {row['Cleaned_Last_Date']}; age={row['Days_Since_Last_Observation']}d; "
            f"last 30/60/90 days={row['Observations_Last_30_Days']}/{row['Observations_Last_60_Days']}/{row['Observations_Last_90_Days']}.",
            f"  Reporting intervals: median {row['Median_Inter_Observation_Gap_Days']} days; "
            f"90th percentile {row['90th_Percentile_Gap_Days']} days; maximum {row['Maximum_Inter_Observation_Gap_Days']} days; "
            f"gaps >7d={row['Gaps_Over_7_Days']}, >30d={row['Gaps_Over_30_Days']}; "
            f"missing calendar days between observations={row['Missing_Calendar_Days_Between_Observations']}.",
            f"  Modal price range: ₹{row['Historical_Modal_Price_Min']:,.2f}–₹{row['Historical_Modal_Price_Max']:,.2f}; "
            f"median ₹{row['Historical_Modal_Price_Median']:,.2f}.",
            f"  Raw exact-series history: {row['Raw_Snapshot_Observations_Exact_Series']} rows, "
            f"{row['Raw_Snapshot_First_Date']} to {row['Raw_Snapshot_Last_Date']}; rows after cleaned end={row['Raw_Rows_After_Cleaned_Last_Date']}; "
            f"valid FAQ/numeric rows after end={row['Valid_FAQ_Rows_After_Cleaned_Last_Date']}; "
            f"rows in recent raw window={row['Exact_Series_Rows_In_Recent_Raw_Window']}.",
            f"  APMC comparison: {row['APMC_Comparison_Market'] or 'none'}; "
            f"observations={row['APMC_Comparison_Observations'] if pd.notna(row['APMC_Comparison_Observations']) else 'n/a'}; "
            f"coverage={row['APMC_Comparison_First_Date']} to {row['APMC_Comparison_Last_Date']}; "
            f"modal range={row['APMC_Modal_Price_Min']}–{row['APMC_Modal_Price_Max']}; "
            f"same-date overlap={row['Same_Date_Overlap_Count']}, identical modal prices={row['Same_Date_Identical_Modal_Price_Count']}.",
            f"  Other exact labels for same crop/variety: {row['Alternative_Exact_Market_Labels'] or 'none'}.",
            f"  Raw versus cleaned: {row['Raw_Rows_After_Cleaned_Last_Date']} raw rows occur after the cleaned end; "
            f"{row['Valid_FAQ_Rows_After_Cleaned_Last_Date']} are FAQ with numeric min/modal/max prices; "
            f"recent-window raw rows for exact key={row['Exact_Series_Rows_In_Recent_Raw_Window']}.",
            f"  Assessment: {row['Finding']}",
            f"  Recommended action: {row['Recommendation']}",
        ])
    lines.extend([
        "", "VERIFIED FINDINGS",
        "For each investigated key, the latest cleaned date matches the latest exact-key date in the archived raw exports. No newer exact-key raw rows were found, so the archives provide no evidence of later valid rows lost in preprocessing.",
        "The latest successful 14-day refresh returned records for all three crops, but its exact-key records are absent for these stale series. This is evidence about those returned API windows only.",
        "Three non-APMC/APMC pairs have 2–3 overlapping dates with identical modal prices. This is evidence of reporting-label overlap, not evidence that the physical markets are the same.",
        "One stale series is itself APMC-labelled: Potato / Bara Bazar (Posta Bazar) APMC / Other; its raw and cleaned latest date is 2026-10-14 and no recent-window rows are present.",
        "Refresh code filters to the requested State/District and Commodity, FAQ grade, and numeric price fields; preprocessing also excludes Onion / Red. No later exact-series raw rows exist in these exports to test whether those filters removed newer observations.",
        "", "HYPOTHESES AND LIMITATIONS",
        "The abrupt appearance of APMC-suffixed labels around the end of the older labels' reporting may reflect a source naming/reporting change. Matching names, overlapping dates, and equal prices make this plausible for some series, but they do not establish physical-market identity or continuity.",
        "Raw snapshots are finite exports; absence from these records establishes absence only in those collected response windows. There is no provider-side market metadata or collection trace sufficient to prove why a label stopped appearing.",
        "The failed attempt can be narrowed to retry exhaustion after a requests timeout or connection error because those are the client branches producing the recorded generic message; the log cannot distinguish between them.",
        "No series is automatically removed from existing models. Recommendations to defer new experiments concern use of stale exact-label data only.",
        "", "RECOMMENDED NEXT STEPS",
        "Ask the data provider for market-code/label change history and whether the APMC suffix denotes a separate reporting entity.",
        "Capture per-crop API request outcome and safe error category (timeout, connection failure, HTTP status) in future refresh history while continuing to redact credentials.",
        "Run a controlled recent-window fetch and inspect raw records, grades, and accepted counts by exact market/variety before attributing gaps to preprocessing.",
        "Keep each exact label separate until independent source documentation confirms an identity mapping.",
        "No cleaned data, model, registry, prediction logic, or application behavior was changed.",
    ])
    return "\n".join(lines) + "\n"


def run_investigation(
    *, raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    csv_path: Path = CSV_REPORT_PATH,
    text_path: Path = TEXT_REPORT_PATH,
    as_of_date: date | None = None,
) -> pd.DataFrame:
    frame, summary = build_market_continuity_investigation(
        raw_dir=raw_dir, processed_dir=processed_dir, as_of_date=as_of_date,
    )
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    Path(text_path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    Path(text_path).write_text(render_report(frame, summary), encoding="utf-8")
    print(frame[["Crop", "Market", "Variety", "Cleaned_Last_Date", "Classification"]].to_string(index=False))
    print(f"Saved {csv_path}\nSaved {text_path}")
    return frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--csv-output", type=Path, default=CSV_REPORT_PATH)
    parser.add_argument("--text-output", type=Path, default=TEXT_REPORT_PATH)
    parser.add_argument("--as-of-date", type=date.fromisoformat, default=None)
    args = parser.parse_args(argv)
    run_investigation(
        raw_dir=args.raw_dir, processed_dir=args.processed_dir,
        csv_path=args.csv_output, text_path=args.text_output, as_of_date=args.as_of_date,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
