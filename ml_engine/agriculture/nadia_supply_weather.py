"""Research-only Nadia onion arrival acquisition, alignment, and event audit."""
from __future__ import annotations

import argparse
from calendar import monthrange
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import requests

from ml_engine.agriculture.district_market_pilot import PILOT_DIR

SUPPLY_DIR = PILOT_DIR / "supply_arrivals"
ARRIVAL_URL = "https://agmarknet.ceda.ashoka.edu.in/api/quantities"
API_PARAMS = {"state_id": 19, "district_id": 336, "commodity_id": 23, "calculation_type": "d", "chart_type": "datadownload"}
ARRIVAL_MONTHS = ("2022-01", "2024-01", "2025-01")
PRICE_COLUMNS = ["Arrival_Date", "Market", "Variety", "Modal_Price", "Min_Price", "Max_Price"]


def _month_start(value: str) -> date:
    return date.fromisoformat(value + "-01")


def fetch_month(start: date, end: date, *, session: requests.Session, output_dir: Path, sleep_seconds: float = 0.5) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch bounded date ranges; split any capped response into smaller ranges."""
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {**API_PARAMS, "start_date": f"{start.isoformat()}T00:00:00Z", "end_date": f"{end.isoformat()}T00:00:00Z"}
    response = None
    for attempt in range(5):
        response = session.post(ARRIVAL_URL, json=payload, timeout=45)
        if response.status_code == 429 or response.status_code >= 500:
            if attempt == 4:
                response.raise_for_status()
            time.sleep(min(20, 2 ** attempt))
            continue
        response.raise_for_status()
        break
    body = response.json()
    records = body.get("data", []) if isinstance(body, dict) else None
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        raise ValueError("CEDA quantity response must contain a data array of records")
    if len(records) >= 1000 and start < end:
        midpoint = start + (end - start) // 2
        left, left_pages = fetch_month(start, midpoint, session=session, output_dir=output_dir, sleep_seconds=sleep_seconds)
        right, right_pages = fetch_month(midpoint.fromordinal(midpoint.toordinal() + 1), end, session=session, output_dir=output_dir, sleep_seconds=sleep_seconds)
        return left + right, left_pages + right_pages
    name = f"{start.isoformat()}_{end.isoformat()}.json"
    raw_path = output_dir / name
    raw_path.write_text(json.dumps(body, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    info = {"start_date": start.isoformat(), "end_date": end.isoformat(), "record_count": len(records), "raw_file": str(raw_path), "sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(), "collected_at_utc": datetime.now(timezone.utc).isoformat()}
    if sleep_seconds:
        time.sleep(sleep_seconds)
    return records, [info]


def collect_arrivals(*, years: tuple[int, ...] = (2022, 2024, 2025), output_dir: Path = SUPPLY_DIR, session: requests.Session | None = None, sleep_seconds: float = 0.5) -> dict[str, Any]:
    """Acquire date-bounded daily arrival snapshots without treating absent rows as zero."""
    active = session or requests.Session()
    raw_dir = Path(output_dir) / "raw" / "pages"
    all_records, pages = [], []
    for year in years:
        for month in range(1, 13):
            start = date(year, month, 1)
            end = date(year, month, monthrange(year, month)[1])
            # Reuse immutable local source snapshots for reproducible reruns.
            existing = sorted(raw_dir.glob(f"{start.isoformat()}_{end.isoformat()}.json"))
            if existing:
                payload = json.loads(existing[0].read_text(encoding="utf-8"))
                rows = payload.get("data", [])
                all_records.extend(rows)
                pages.append({"start_date": start.isoformat(), "end_date": end.isoformat(), "record_count": len(rows), "raw_file": str(existing[0]), "sha256": hashlib.sha256(existing[0].read_bytes()).hexdigest(), "collected_at_utc": datetime.fromtimestamp(existing[0].stat().st_mtime, timezone.utc).isoformat(), "reused": True})
            else:
                rows, refs = fetch_month(start, end, session=active, output_dir=raw_dir, sleep_seconds=sleep_seconds)
                all_records.extend(rows)
                pages.extend(refs)
    normalized = normalize_arrivals(all_records)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(out / "historical_market_arrivals.csv", index=False)
    manifest = {"provider":"CEDA Agri Market Data API", "underlying_source":"AGMARKNET / Directorate of Marketing and Inspection, Ministry of Agriculture and Farmers Welfare", "api_url":ARRIVAL_URL, "terms_url":"https://ceda.ashoka.edu.in/api-terms-conditions/", "citation":"CEDA Agri Market Data (CEDA-AMD), Centre for Economic Data & Analysis, Ashoka University, https://ceda.ashoka.edu.in/agmarknet", "query":API_PARAMS, "years":list(years), "snapshot_count":len(pages), "source_rows":len(all_records), "normalized_rows":len(normalized), "missing_rows_mean_no_record_not_zero":True, "variety_dimension_available":False, "pages":pages, "generated_at_utc":datetime.now(timezone.utc).isoformat()}
    (out / "collection_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    return manifest


def normalize_arrivals(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Keep quantity source grain and explicit unit/quality uncertainty."""
    rows=[]
    for record in records:
        raw_date = pd.to_datetime(record.get("t"), errors="coerce")
        qty = pd.to_numeric(pd.Series([record.get("qty")]), errors="coerce").iloc[0]
        name = str(record.get("market_name", "")).strip()
        status = "valid_quantity" if pd.notna(qty) and qty >= 0 else "invalid_or_missing_quantity"
        rows.append({"observation_date":raw_date.date().isoformat() if pd.notna(raw_date) else "", "state":record.get("state", ""), "district":record.get("district_name", ""), "market_exact":name, "market_id":record.get("market_id", ""), "crop":record.get("cmdty", ""), "variety":None, "arrival_quantity":float(qty) if pd.notna(qty) else np.nan, "arrival_unit":None, "unit_status":"unit_not_returned_by_quantity_endpoint; do_not_assume", "source":"CEDA Agri Market Data API / AGMARKNET", "source_record":json.dumps(record, ensure_ascii=False, sort_keys=True), "collected_at_utc":datetime.now(timezone.utc).isoformat(), "quality_status":status})
    return pd.DataFrame(rows, columns=["observation_date","state","district","market_exact","market_id","crop","variety","arrival_quantity","arrival_unit","unit_status","source","source_record","collected_at_utc","quality_status"])


def align_arrivals(arrivals: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Exact market/date/crop alignment only; quantity remains variety-unspecified."""
    qty = arrivals.copy()
    price = prices.copy()
    qty["observation_date"] = pd.to_datetime(qty.observation_date, errors="coerce").dt.normalize()
    price["Arrival_Date"] = pd.to_datetime(price.Arrival_Date, dayfirst=True, errors="coerce").dt.normalize()
    for column in ("Modal_Price", "Min_Price", "Max_Price"):
        price[column] = pd.to_numeric(price[column], errors="coerce")
    key_columns=["Arrival_Date","Market","Variety"]
    duplicate_keys = set(price.dropna(subset=["Arrival_Date"]).groupby(key_columns,dropna=False).size().loc[lambda x:x>1].index)
    price["key"] = list(zip(price.Arrival_Date, price.Market, price.Variety))
    valid = price.loc[~price.key.isin(duplicate_keys) & price.Arrival_Date.notna() & price.Modal_Price.gt(0) & price.Min_Price.le(price.Modal_Price) & price.Modal_Price.le(price.Max_Price)].copy()
    grouped = valid.groupby(["Arrival_Date","Market"], dropna=False).agg(exact_varieties_with_valid_price=("Variety","nunique"), exact_price_records=("Modal_Price","size"), modal_price_min=("Modal_Price","min"), modal_price_max=("Modal_Price","max")).reset_index()
    combined = qty.merge(grouped, left_on=["observation_date","market_exact"], right_on=["Arrival_Date","Market"], how="left", validate="many_to_one")
    combined["alignment_status"] = np.where(combined.exact_price_records.notna(), "market_date_match_variety_unavailable", "no_exact_market_date_price_match")
    combined["variety_match_status"] = "not_possible_arrival_source_has_no_variety_dimension"
    combined["quantity_reused_across_price_varieties"] = False
    return combined.drop(columns=["Arrival_Date","Market"], errors="ignore")


def select_asof_weather_forecasts(frame: pd.DataFrame, issue_time: Any) -> pd.DataFrame:
    """Select only archived forecast products actually issued by the issue time."""
    required={"dataset_type","issued_at_utc"}
    if missing := sorted(required-set(frame.columns)):
        raise ValueError(f"Weather frame missing required fields: {', '.join(missing)}")
    if not frame.dataset_type.astype(str).str.casefold().eq("forecast").all():
        raise ValueError("Historical observations/reanalysis cannot be treated as forecasts")
    issued=pd.to_datetime(frame.issued_at_utc,utc=True,errors="coerce")
    cutoff=pd.Timestamp(issue_time)
    cutoff=cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    return frame.loc[issued.notna() & issued.le(cutoff)].copy()


def investigate_large_events(pilot_dir: Path = PILOT_DIR, arrival_frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """Audit 131 event rows using only earlier-reported market arrival observations."""
    root=Path(pilot_dir)
    predictions=pd.read_csv(root / "experiments" / "error_analysis.csv")
    events=predictions.loc[predictions.large_movement_20pct.astype(str).str.casefold().eq("true")].copy()
    events["issue_date"]=pd.to_datetime(events.issue_date, errors="coerce").dt.normalize()
    events["target_date"]=pd.to_datetime(events.target_date, errors="coerce").dt.normalize()
    if arrival_frame is None:
        arrival_frame=pd.read_csv(root / "supply_arrivals" / "historical_market_arrivals.csv")
    arrival_frame=arrival_frame.copy()
    arrival_frame["observation_date"]=pd.to_datetime(arrival_frame.observation_date, errors="coerce").dt.normalize()
    arrival_frame["arrival_quantity"]=pd.to_numeric(arrival_frame.arrival_quantity, errors="coerce")
    rows=[]
    for event in events.itertuples(index=False):
        known=arrival_frame.loc[arrival_frame.market_exact.astype(str).eq(str(event.market)) & arrival_frame.observation_date.lt(event.issue_date) & arrival_frame.quality_status.eq("valid_quantity")].sort_values("observation_date")
        latest=known.iloc[-1] if len(known) else None
        prior_candidates = known.loc[known.observation_date.lt(latest.observation_date - pd.DateOffset(days=7))] if latest is not None else known.iloc[0:0]
        previous=prior_candidates.iloc[-1] if len(prior_candidates) else None
        rows.append({"district":"Nadia","crop":"Onion","market_exact":event.market,"variety_exact":event.variety,"issue_date":event.issue_date.date().isoformat(),"target_date":event.target_date.date().isoformat(),"horizon_days":int(event.horizon_days),"actual_price_change":event.actual_price_change,"large_move_20pct":True,"arrival_market_match":latest is not None,"latest_prior_arrival_date":latest.observation_date.date().isoformat() if latest is not None else "","days_before_issue":(event.issue_date-latest.observation_date).days if latest is not None else "","latest_prior_arrival_quantity":latest.arrival_quantity if latest is not None else np.nan,"arrival_unit":latest.arrival_unit if latest is not None else "","previous_prior_arrival_date":previous.observation_date.date().isoformat() if previous is not None else "","previous_prior_arrival_quantity":previous.arrival_quantity if previous is not None else np.nan,"arrival_change_vs_prior_7plus_days":latest.arrival_quantity-previous.arrival_quantity if latest is not None and previous is not None else np.nan,"arrival_change_percent_vs_prior_7plus_days":(latest.arrival_quantity-previous.arrival_quantity)/abs(previous.arrival_quantity)*100 if latest is not None and previous is not None and previous.arrival_quantity else np.nan,"source_availability_caveat":"API collection timestamp is retrospective; observation strictly before issue date is used, but original publication timestamp is unavailable; predictor availability not proven","event_causality":"not assessed"})
    return pd.DataFrame(rows)


def build_research_assets(pilot_dir: Path = PILOT_DIR) -> dict[str, Any]:
    root=Path(pilot_dir)
    arrivals=pd.read_csv(root / "supply_arrivals" / "historical_market_arrivals.csv")
    prices=pd.read_csv(root / "historical_observations.csv", dtype=str, keep_default_na=False)
    aligned=align_arrivals(arrivals,prices)
    aligned.to_csv(root / "supply_arrivals" / "arrival_price_market_date_alignment.csv",index=False)
    events=investigate_large_events(root,arrivals)
    events.to_csv(root / "supply_arrivals" / "large_price_change_event_arrivals.csv",index=False)
    # Keep forecast products and historical observation products in distinct files/directories.
    weather_dir=root / "weather"
    (weather_dir / "historical_observations").mkdir(parents=True,exist_ok=True)
    (weather_dir / "forecasts_as_issued").mkdir(parents=True,exist_ok=True)
    mapping=json.loads((root / "weather_mapping_investigation.json").read_text())
    (weather_dir / "dataset_alignment_plan.json").write_text(json.dumps({"agricultural_location_status":mapping.get("status","unmapped"),"historical_weather":{"directory":"historical_observations/","source_status":"not_collected_no_validated_nadia_production_coordinate","use":"retrospective covariate only; not a substitute for weather known at forecast issue time"},"weather_forecasts":{"directory":"forecasts_as_issued/","source_status":"not_collected","required_fields":["issued_at_utc","valid_date","latitude","longitude","variable","value","unit","provider","model_run","source_snapshot"],"use":"only forecasts with issued_at_utc <= forecast issue time may be used"},"spatial_alignment":"Do not align without verified production geometry/location and documented grid-cell method.","market_arrivals":{"source":"CEDA AGMARKNET quantities endpoint","grain":"market × date × commodity; no variety","alignment":"exact market label and date only; no fuzzy match or variety broadcast"},"price_data":{"source":"locally preserved Data.gov.in/AGMARKNET price snapshots","grain":"market × date × commodity × variety","conflicts":"exclude from price matching"},"production_data":{"source":"official West Bengal horticulture estimates","grain":"district × crop × reporting year"}},indent=2)+"\n",encoding="utf-8")
    return {"arrival_rows":len(arrivals),"arrival_markets":sorted(arrivals.market_exact.dropna().astype(str).unique().tolist()),"market_date_matches":int(aligned.alignment_status.eq("market_date_match_variety_unavailable").sum()),"unmatched_arrival_records":int(aligned.alignment_status.eq("no_exact_market_date_price_match").sum()),"variety_matched_records":0,"large_events":len(events),"events_with_prior_market_arrival_observation":int(events.arrival_market_match.sum()),"events_with_comparable_7day_prior_arrival":int(events.arrival_change_vs_prior_7plus_days.notna().sum()),"arrival_predictor_availability_proven":False,"weather_status":mapping.get("status","unmapped")}


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect",action="store_true")
    parser.add_argument("--years",nargs="+",type=int,default=[2022,2024,2025])
    parser.add_argument("--pilot-dir",type=Path,default=PILOT_DIR)
    args=parser.parse_args()
    if args.collect:
        collect_arrivals(years=tuple(args.years),output_dir=args.pilot_dir / "supply_arrivals")
    result=build_research_assets(args.pilot_dir)
    print(json.dumps(result,indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
