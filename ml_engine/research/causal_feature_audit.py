"""Read-only Stage 3.3 evidence audit; no retrospective data is presumed available."""
from __future__ import annotations
import hashlib
import json
import math
import os
from datetime import datetime
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'research/west_bengal'
STAGE31 = BASE / 'stage_3_1_run2'
STAGE32 = BASE / 'stage_3_2'
OUTPUT = BASE / 'stage_3_3'
IDENTITY = ['district', 'commodity', 'market', 'variety', 'grade', 'horizon_days']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def available_at_issue(available_at, issue_at, *, mapping_verified, unit_verified=True):
    """Require timezone-aware, evidence-backed availability and geographic mapping."""
    if not mapping_verified or not unit_verified or available_at is None or issue_at is None:
        return False
    if not isinstance(available_at, datetime) or not isinstance(issue_at, datetime):
        return False
    if available_at.utcoffset() is None or issue_at.utcoffset() is None:
        return False
    return available_at <= issue_at


def post_holdout_targets(observations, horizon, old_last_target):
    """Count exact-target pairs after a series' last inspected target; no imputation."""
    lookup = {pd.Timestamp(r['date']): float(r['price']) for r in observations}
    if len(lookup) != len(observations): raise ValueError('Duplicate dates in exact series')
    result = []
    for origin in sorted(lookup):
        target = origin + pd.Timedelta(horizon, unit='D')
        if target > pd.Timestamp(old_last_target) and target in lookup:
            result.append((origin, target))
    return result


def features():
    return [
        {'feature':'calendar_weekday_month', 'status':'conditionally_eligible', 'availability':'Deterministic calendar known at issue time, subject to verified issue timestamp.', 'reason':'Not external; no historical label is needed.'},
        {'feature':'festival_calendar', 'status':'not_qualified', 'availability':'Historical as-announced calendar and local applicability not validated.', 'reason':'Do not reconstruct announcements or local observance retrospectively.'},
        {'feature':'lagged_modal_price', 'status':'not_qualified', 'availability':'Original publication and revision timestamps absent.', 'reason':'Collection timestamp is retrospective and not first publication; historical issue-time availability cannot be demonstrated.'},
        {'feature':'rolling_price_statistics', 'status':'not_qualified', 'availability':'Depends on individual lagged prices being available before issue.', 'reason':'No row-level publication and revision timestamps.'},
        {'feature':'historical_seasonal_price', 'status':'not_qualified', 'availability':'Depends on historical prices and training labels available before issue.', 'reason':'Original publication and revision timestamps not established.'},
        {'feature':'market_arrivals', 'status':'not_qualified', 'availability':'Retrospective CEDA collection; no publication or revision times.', 'reason':'Unit and conversion unverified; variety granularity and exact availability unresolved.'},
        {'feature':'weather_observations', 'status':'not_qualified', 'availability':'Backfill collection time is later than historical origins; revisions possible.', 'reason':'No validated district production-area mapping; Kolkata grid point is not a substitute.'},
        {'feature':'weather_forecasts', 'status':'not_qualified', 'availability':'No archived as-issued district forecasts in the retained research datasets.', 'reason':'Forecast issue time and geographic mapping are not established.'},
        {'feature':'other_market_prices', 'status':'not_qualified', 'availability':'No verified issue-time publication or revision information.', 'reason':'No verified market identity or contemporaneous information-transfer mapping.'},
        {'feature':'annual_production', 'status':'not_qualified', 'availability':'Historical estimate release and revision dates are not aligned.', 'reason':'Sparse annual district totals do not establish market-level availability or season.'},
    ]


def run(output=OUTPUT):
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'backend.config.settings')
    sys.path.insert(0, str(ROOT / 'backend'))
    import django
    django.setup()
    from predictions.research_observations import load_research_dataset
    old = json.loads((STAGE31 / 'summary.json').read_text())
    hashes = {}
    for rel, expected in old['source_sha256'].items():
        path = (BASE / rel).resolve()
        if not path.is_relative_to(BASE.resolve()) or sha256(path) != expected: raise ValueError('Source hash differs from Stage 3.1')
        hashes[rel] = expected
    for path in (STAGE31/'summary.json', STAGE31/'eligibility.csv', STAGE31/'forecasts.csv', STAGE32/'summary.json', STAGE32/'README.md', ROOT/'documentation/nadia_supply_data_qualification.md', ROOT/'documentation/weather_intelligence.md'):
        hashes[str(path.relative_to(ROOT))] = sha256(path)
    eligible = pd.read_csv(STAGE31/'eligibility.csv'); eligible = eligible[eligible.eligible]
    forecasts = pd.read_csv(STAGE31/'forecasts.csv')
    holdout = forecasts[(forecasts['split'] == 'holdout') & (forecasts.model == 'persistence')]
    last = holdout.groupby(IDENTITY).target_date.max()
    data = {d:load_research_dataset(d, project_root=ROOT) for d in sorted(eligible.district.unique())}
    rows = []
    for item in eligible.to_dict('records'):
        key = tuple(item[k] for k in IDENTITY)
        if key not in last: raise ValueError('Missing historical holdout boundary')
        obs = []
        for r in data[item['district']]['observations']:
            if (r['_market'],r['_variety'],r['grade']) != (item['market'],item['variety'],item['grade']) or r['conflict_status'] != 'conflict_free' or r['observation_date'] is None: continue
            try:
                lo, price, hi = (float(r[k]) for k in ('_min','_modal','_max'))
                if not all(math.isfinite(v) and v > 0 for v in (lo,price,hi)) or not lo <= price <= hi: continue
            except (TypeError, ValueError): continue
            obs.append({'date':r['observation_date'], 'price':price})
        pairs = post_holdout_targets(obs, item['horizon_days'], last[key])
        rows.append({**{k:item[k] for k in IDENTITY}, 'old_holdout_last_target':last[key], 'valid_observations':len(obs), 'post_old_holdout_exact_pairs':len(pairs), 'earliest_post_target':min((p[1] for p in pairs),default=pd.NaT), 'latest_post_target':max((p[1] for p in pairs),default=pd.NaT), 'issue_time_availability_evidence':'missing', 'new_final_test_eligible':False, 'reason':'Original row publication/revision timestamps and issue-time availability are not verified; post-holdout counts are descriptive.'})
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(rows).to_csv(out/'eligibility.csv', index=False)
    pd.DataFrame(features()).to_csv(out/'feature_qualification.csv',index=False)
    config={'status':'deferred_no_qualified_issue_time_price_feed', 'population':'Stage 3.1 eligible exact onion district/market/variety/grade series; excludes Kolkata and bounded samples', 'horizons':[1,7], 'old_holdout_policy':'No Stage 3.1 or 3.2 inspected holdout is treated as new final test', 'minimum_train_pairs':50, 'minimum_validation_pairs':15, 'minimum_final_pairs':15, 'models':['persistence','training_median','seasonal_naive','xgboost_if_features_qualified'], 'metrics':['mae','rmse','mape_excluding_zero','forecast_count','large_change_secondary'], 'final_holdout_start':None, 'final_holdout_end':None, 'boundary_status':'not_prespecified_without_qualified_post_holdout_data', 'forecast_results':'not_run'}
    (out/'config.json').write_text(json.dumps(config,indent=2,sort_keys=True)+'\n')
    (out/'source_hashes.json').write_text(json.dumps({'sources':hashes,'audit_code_sha256':sha256(Path(__file__))},indent=2,sort_keys=True)+'\n')
    return out

if __name__ == '__main__': print(run())
