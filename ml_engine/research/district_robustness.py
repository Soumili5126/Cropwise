"""Read-only Stage 3.1 checks and isolated descriptive robustness analysis."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / 'research/west_bengal/stage_3_1_run2'
OUTPUT = ROOT / 'research/west_bengal/stage_3_2'
IDENTITY = ['district', 'commodity', 'market', 'variety', 'grade', 'horizon_days']
MODELS = {'persistence', 'training_median', 'seasonal_7_day', 'xgboost'}


def hashfile(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calculate(group):
    errors = group.predicted.to_numpy(float) - group.actual.to_numpy(float)
    actual = group.actual.to_numpy(float)
    if not len(errors) or not np.isfinite(errors).all(): raise ValueError('Invalid forecast data')
    mask = actual != 0
    return {'n': len(errors), 'mae': float(np.mean(abs(errors))), 'rmse': float(np.sqrt(np.mean(errors**2))), 'mape_percent': float(np.mean(abs(errors[mask] / actual[mask]))*100) if mask.any() else None, 'mape_excluded_zero': int((~mask).sum())}


def validate_forecasts(forecasts, reported, summary):
    required = IDENTITY + ['split', 'window', 'model', 'origin_date', 'target_date', 'actual', 'origin_price', 'predicted', 'large_change']
    if forecasts[required].isna().any().any(): raise ValueError('Missing required forecast fields')
    keys = IDENTITY + ['split', 'window', 'origin_date', 'target_date']
    if forecasts.duplicated(keys + ['model']).any(): raise ValueError('Duplicate model forecasts')
    for _, group in forecasts.groupby(keys, sort=False):
        if set(group.model) != MODELS or group.actual.nunique() != 1 or group.origin_price.nunique() != 1: raise ValueError('Models do not share aligned observations')
    large = (abs(forecasts.actual / forecasts.origin_price - 1) >= .10)
    if not (large == forecasts.large_change).all(): raise ValueError('Large-change membership mismatch')
    checks = []
    metric_keys = IDENTITY + ['split', 'model']
    for key, group in forecasts.groupby(metric_keys, sort=True):
        found = reported
        for col, value in zip(metric_keys, key): found = found.loc[found[col].eq(value)]
        if len(found) != 1: raise ValueError('Series metrics missing or duplicated')
        calc = calculate(group); row = found.iloc[0]
        for col in ('n', 'mae', 'rmse', 'mape_percent', 'mape_excluded_zero'):
            if not np.isclose(calc[col], row[col], rtol=1e-9, atol=1e-8, equal_nan=True): raise ValueError(f'Series metric mismatch: {col}')
        checks.append(1)
    if len(checks) != len(reported): raise ValueError('Unmatched series metrics')
    for record in summary['aggregate_forecast_weighted']:
        g = forecasts[(forecasts.horizon_days == record['horizon_days']) & (forecasts.split == record['split']) & (forecasts.model == record['model'])]
        calc = calculate(g)
        for col in ('n', 'mae', 'rmse', 'mape_percent', 'mape_excluded_zero'):
            if not np.isclose(calc[col], record[col], rtol=1e-9, atol=1e-8, equal_nan=True): raise ValueError(f'Pooled metric mismatch: {col}')
    return {'series_metric_rows_verified':len(checks), 'pooled_metric_rows_verified':len(summary['aggregate_forecast_weighted']), 'forecast_rows':len(forecasts)}


def comparisons(forecasts, dimensions):
    records = []
    for key, group in forecasts.groupby(dimensions, sort=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        result = dict(zip(dimensions, key))
        for model, values in group.groupby('model'):
            m = calculate(values)
            result[f'{model}_n'] = m['n']; result[f'{model}_mae'] = m['mae']; result[f'{model}_rmse'] = m['rmse']
        if set(group.model) != MODELS: raise ValueError('Missing model')
        best = min(MODELS, key=lambda model: (result[f'{model}_mae'], model))
        result['best_model'] = best
        for model in sorted(MODELS):
            delta = result[f'{model}_mae'] - result['persistence_mae']
            result[f'{model}_mae_difference_vs_persistence'] = delta
            result[f'{model}_mae_difference_vs_persistence_percent'] = 100 * delta / result['persistence_mae'] if result['persistence_mae'] else None
        records.append(result)
    return pd.DataFrame(records)


def sensitivity_pairs(obs, start, end, horizon):
    """Persistence only, fixed original window dates; no missing prices are imputed."""
    lookup = {pd.Timestamp(r['date']): float(r['price']) for r in obs}
    if len(lookup) != len(obs): raise ValueError('Duplicate exact-series dates')
    rows = []
    for origin, price in sorted(lookup.items()):
        target = origin + pd.Timedelta(days=int(horizon))
        if start <= origin <= end and target in lookup:
            rows.append({'origin_date':origin.strftime('%Y-%m-%d'), 'actual':lookup[target], 'predicted':price, 'has_prior7':origin - pd.Timedelta(days=7) in lookup})
    return rows


def load_sensitivity(forecasts):
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'backend.config.settings')
    sys.path.insert(0, str(ROOT / 'backend'))
    import django
    django.setup()
    from predictions.research_observations import load_research_dataset
    data = {d: load_research_dataset(d, project_root=ROOT) for d in sorted(forecasts.district.unique())}
    rows = []
    persistence = forecasts[forecasts.model == 'persistence']
    dimensions = IDENTITY + ['split', 'window']
    for key, original in persistence.groupby(dimensions, sort=True):
        identity = dict(zip(dimensions, key)); obs=[]
        for r in data[identity['district']]['observations']:
            if (r['_market'], r['_variety'], r['grade']) != (identity['market'], identity['variety'], identity['grade']) or r['conflict_status'] != 'conflict_free' or r['observation_date'] is None: continue
            try:
                lo, price, hi = (float(r[k]) for k in ('_min','_modal','_max'))
                if not all(math.isfinite(v) and v > 0 for v in (lo, price, hi)) or not lo <= price <= hi: continue
            except (TypeError, ValueError): continue
            obs.append({'date':r['observation_date'], 'price':price})
        alt = pd.DataFrame(sensitivity_pairs(obs, pd.Timestamp(original.origin_date.min()), pd.Timestamp(original.origin_date.max()), identity['horizon_days']))
        strict = alt[alt.has_prior7]
        expected = original.set_index('origin_date').sort_index()
        actual = strict.set_index('origin_date').sort_index()
        if set(actual.index) != set(expected.index) or not np.allclose(actual.loc[expected.index, 'actual'], expected.actual) or not np.allclose(actual.loc[expected.index, 'predicted'], expected.predicted): raise ValueError('Source-derived strict persistence rows do not match saved forecasts')
        for population, subset in [('strict',strict), ('additional_no_prior7',alt[~alt.has_prior7]), ('alternative_all',alt)]:
            result = {**identity, 'population':population, 'n':len(subset)}
            result.update(calculate(subset) if len(subset) else {'mae':None, 'rmse':None, 'mape_percent':None, 'mape_excluded_zero':0})
            rows.append(result)
    return pd.DataFrame(rows)


def run(output=OUTPUT):
    input_names = ['README.md', 'forecasts.csv', 'metrics.csv', 'eligibility.csv', 'summary.json']
    input_hashes = {name:hashfile(INPUT / name) for name in input_names}
    summary = json.loads((INPUT/'summary.json').read_text())
    base = ROOT / 'research/west_bengal'
    for rel, expected in summary['source_sha256'].items():
        path = (base / rel).resolve()
        if not path.is_relative_to(base.resolve()) or hashfile(path) != expected: raise ValueError('Stage 3.1 source hash mismatch')
    frame = pd.read_csv(INPUT/'forecasts.csv'); reported = pd.read_csv(INPUT/'metrics.csv'); eligibility = pd.read_csv(INPUT/'eligibility.csv')
    verification = validate_forecasts(frame, reported, summary)
    eligible = eligibility[eligibility.eligible].drop_duplicates(IDENTITY)
    if len(eligible) != summary['eligible_series_horizons'] or len(frame[IDENTITY].drop_duplicates()) != len(eligible): raise ValueError('Eligibility count mismatch')
    per_series = comparisons(frame, IDENTITY + ['split'])
    pooled = comparisons(frame, ['horizon_days', 'split'])
    winners = {(int(x.horizon_days), x.split):x.best_model for x in pooled.itertuples()}
    per_series['agrees_with_pooled_winner'] = per_series.apply(lambda r: r['best_model'] == winners[(int(r.horizon_days),r['split'])], axis=1)
    windows = comparisons(frame, IDENTITY + ['split','window'])
    pooled_windows = comparisons(frame, ['horizon_days','split','window'])
    large = frame[frame.large_change]
    large_series = comparisons(large, IDENTITY + ['split'])
    large_pooled = comparisons(large, ['horizon_days','split'])
    sensitivity = load_sensitivity(frame)
    out = Path(output); out.mkdir(parents=True, exist_ok=False)
    for name, value in [('per_series.csv',per_series), ('validation_windows.csv',windows), ('pooled_windows.csv',pooled_windows), ('large_change_series.csv',large_series), ('large_change_pooled.csv',large_pooled), ('sensitivity.csv',sensitivity), ('pooled.csv',pooled)]: value.to_csv(out/name,index=False)
    meta = {'stage_3_1_run':'stage_3_1_run2', 'input_sha256':input_hashes, 'analysis_code_sha256':hashfile(Path(__file__)), 'source_files_verified':len(summary['source_sha256']), 'metric_verification':verification, 'sensitivity':'Persistence-only, exact target, fixed Stage 3.1 origin-date window. Compare strict 7-day prior to additional origins without it; no filling or model refit.', 'large_change':'absolute actual-vs-origin change >=10%; outcome-defined retrospective subset', 'aggregation':'forecast-weighted; series comparisons are separate', 'production_promotion':False}
    (out/'summary.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    return out

if __name__ == '__main__': print(run())
