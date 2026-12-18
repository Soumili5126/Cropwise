"""Isolated grade-specific district evaluation; never loads production models or writes source data."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'research/west_bengal/stage_3_1_run2'
DISTRICTS = ('Nadia', 'Hooghly', 'Purba Bardhaman')
PILOT_DIRS = {'Nadia': 'nadia_onion', 'Hooghly': 'hooghly_onion', 'Purba Bardhaman': 'purba_bardhaman_onion'}
PARAMETERS = {'n_estimators': 40, 'max_depth': 2, 'learning_rate': 0.05, 'objective': 'reg:squarederror', 'n_jobs': 1, 'random_state': 42, 'tree_method': 'hist'}
CONFIG = {'minimum_observations': 120, 'minimum_span_days': 365, 'minimum_train_pairs': 50, 'minimum_validation_pairs': 15, 'minimum_holdout_pairs': 15, 'validation_windows': 3, 'validation_fraction': 0.20, 'holdout_fraction': 0.20, 'large_change_percent': 10, 'models': ['persistence', 'training_median', 'seasonal_7_day', 'xgboost'], 'xgboost': PARAMETERS}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if not len(actual) or actual.shape != predicted.shape or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError('Expected non-empty finite equal-length arrays')
    errors = predicted - actual
    mask = actual != 0
    return {'n': len(actual), 'mae': float(np.mean(abs(errors))), 'rmse': float(np.sqrt(np.mean(errors**2))), 'mape_percent': float(np.mean(abs(errors[mask] / actual[mask])) * 100) if mask.any() else None, 'mape_excluded_zero': int((~mask).sum())}


def exact_pairs(observations, horizon):
    """One exact identity; exact horizon target and exact 7-day prior, no fill."""
    if horizon not in (1, 7): raise ValueError('Invalid horizon')
    if not observations or len({(r['district'], r['commodity'], r['market'], r['variety'], r['grade']) for r in observations}) != 1:
        raise ValueError('Exactly one full series identity is required')
    ordered = sorted(observations, key=lambda r: r['date'])
    if len({r['date'] for r in ordered}) != len(ordered): raise ValueError('Duplicate dates must be resolved before evaluation')
    lookup = {r['date']: float(r['price']) for r in ordered}
    out = []
    for row in ordered:
        d = row['date']; price = float(row['price'])
        target, prior = d + pd.Timedelta(days=horizon), d - pd.Timedelta(days=7)
        if target in lookup and prior in lookup:
            out.append({'origin': d, 'target': target, 'current': price, 'prior7': lookup[prior], 'actual': lookup[target]})
    return out


def split_windows(pairs, horizon):
    """Reserve chronological holdout; training targets strictly precede each window origin."""
    pairs = sorted(pairs, key=lambda p: p['origin'])
    n = len(pairs); val_start = int(n * .60); test_start = int(n * .80)
    if val_start == test_start: return []
    val_indices = np.array_split(np.arange(val_start, test_start), 3)
    windows = []
    for i, indices in enumerate(val_indices):
        if not len(indices): return []
        evaluation = [pairs[int(j)] for j in indices]
        train = [p for p in pairs[:int(indices[0])] if p['target'] < evaluation[0]['origin']]
        windows.append(('validation', i + 1, train, evaluation))
    evaluation = pairs[test_start:]
    if not evaluation: return []
    train = [p for p in pairs[:test_start] if p['target'] < evaluation[0]['origin']]
    windows.append(('holdout', 1, train, evaluation))
    if len(windows[0][2]) < CONFIG['minimum_train_pairs'] or test_start-val_start < CONFIG['minimum_validation_pairs'] or len(evaluation) < CONFIG['minimum_holdout_pairs']:
        return []
    return windows


def score_windows(identity, horizon, windows):
    forecasts = []
    for split, window, train, evaluation in windows:
        if not train or max(p['target'] for p in train) >= evaluation[0]['origin']: raise ValueError('Training target leakage')
        model = XGBRegressor(**PARAMETERS)
        model.fit([[p['current'], p['prior7']] for p in train], [p['actual'] for p in train], verbose=False)
        predicted = model.predict([[p['current'], p['prior7']] for p in evaluation])
        median = float(np.median([p['actual'] for p in train]))
        for pair, xgb in zip(evaluation, predicted):
            preds = {'persistence': pair['current'], 'training_median': median, 'seasonal_7_day': pair['prior7'], 'xgboost': float(xgb)}
            for name, prediction in preds.items():
                forecasts.append({**identity, 'horizon_days': horizon, 'split': split, 'window': window, 'model': name, 'origin_date': pair['origin'].date().isoformat(), 'target_date': pair['target'].date().isoformat(), 'training_origin_start': train[0]['origin'].date().isoformat(), 'training_origin_end': train[-1]['origin'].date().isoformat(), 'training_target_end': max(p['target'] for p in train).date().isoformat(), 'actual': pair['actual'], 'origin_price': pair['current'], 'predicted': prediction, 'large_change': abs(pair['actual'] / pair['current'] - 1) >= .10})
    return forecasts


def run(output=OUTPUT):
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'backend.config.settings')
    import sys
    sys.path.insert(0, str(ROOT / 'backend'))
    import django
    django.setup()
    from predictions.research_observations import load_research_dataset, PILOTS
    from predictions.research_progress import _read_approved_json
    out = Path(output)
    # Do not overwrite an existing research run.
    out.mkdir(parents=True, exist_ok=False)
    forecasts, eligibility, hashes = [], [], {}
    base = ROOT / 'research/west_bengal'
    for district in DISTRICTS:
        source = PILOTS[district]
        data = load_research_dataset(district, project_root=ROOT)
        for key in ('manifest', 'summary', 'history', 'conflicts', 'qualification'):
            hashes[source[key]] = sha256(base / source[key])
        for page in data['manifest']['pages']:
            rel = f"{source['directory']}/{page.get('snapshot_path') or page.get('file')}"
            hashes[rel] = sha256(base / rel)
        groups = {}
        for row in data['observations']:
            identity = (row['_market'], row['_variety'], row['grade'])
            if not all(identity): continue
            if row['conflict_status'] != 'conflict_free' or row['observation_date'] is None: continue
            try:
                lo, price, hi = (float(row[k]) for k in ('_min', '_modal', '_max'))
                if not all(math.isfinite(x) and x > 0 for x in (lo, price, hi)) or not lo <= price <= hi: continue
            except (ValueError, TypeError): continue
            groups.setdefault(identity, []).append({'date': pd.Timestamp(row['observation_date']), 'price': price, 'district': district, 'commodity': 'onion', 'market': identity[0], 'variety': identity[1], 'grade': identity[2]})
        pilot = base / 'pilots' / PILOT_DIRS[district]
        for horizon in (1, 7):
            readiness = pilot / f'horizon_{horizon}_day_readiness.csv'
            hashes[str(readiness.relative_to(base))] = sha256(readiness)
            with readiness.open(encoding='utf-8-sig', newline='') as f:
                approved = {(r['market_exact'], r['variety_exact']) for r in csv.DictReader(f) if r['predictive_experiment_eligible'].casefold() == 'true'}
            for (market, variety, grade), obs in sorted(groups.items()):
                identity = {'state': 'West Bengal', 'district': district, 'commodity': 'onion', 'market': market, 'variety': variety, 'grade': grade}
                reason = None
                if (market, variety) not in approved: reason = 'Existing horizon-specific research screen not passed.'
                elif len(obs) < CONFIG['minimum_observations'] or (max(r['date'] for r in obs)-min(r['date'] for r in obs)).days < CONFIG['minimum_span_days']: reason = 'Insufficient grade-specific history.'
                try:
                    pairs = exact_pairs(obs, horizon)
                    windows = split_windows(pairs, horizon)
                except ValueError:
                    pairs, windows = [], []
                    reason = reason or 'Ambiguous date or identity.'
                if not reason and not windows: reason = 'Insufficient aligned pairs or chronological split sizes.'
                eligibility.append({**identity, 'horizon_days': horizon, 'observations':len(obs), 'aligned_pairs':len(pairs), 'eligible':reason is None, 'reason':reason})
                if reason is None: forecasts.extend(score_windows(identity, horizon, windows))
    if not forecasts: raise RuntimeError('No eligible series; no evaluation results published.')
    frame = pd.DataFrame(forecasts)
    frame.to_csv(out / 'forecasts.csv', index=False)
    pd.DataFrame(eligibility).to_csv(out / 'eligibility.csv', index=False)
    rows = []
    keys = ['district', 'commodity', 'market', 'variety', 'grade', 'horizon_days', 'split', 'model']
    for key, group in frame.groupby(keys, sort=True, dropna=False):
        result = dict(zip(keys, key)); result.update(metrics(group.actual, group.predicted)); result['windows'] = int(group.window.nunique())
        large = group.loc[group.large_change]
        result['large_change_n'] = len(large); result['large_change_mae'] = metrics(large.actual, large.predicted)['mae'] if len(large) else None
        rows.append(result)
    pd.DataFrame(rows).to_csv(out / 'metrics.csv', index=False)
    aggregate = []
    for key, group in frame.groupby(['horizon_days', 'split', 'model'], sort=True):
        result = dict(zip(['horizon_days', 'split', 'model'], key)); result['horizon_days'] = int(result['horizon_days']); result.update(metrics(group.actual, group.predicted)); aggregate.append(result)
    (out / 'summary.json').write_text(json.dumps({'scope':'research only; no production promotion', 'config':CONFIG, 'source_sha256':hashes, 'code_sha256':sha256(Path(__file__)), 'python':platform.python_version(), 'pandas':pd.__version__, 'numpy':np.__version__, 'xgboost':__import__('xgboost').__version__, 'eligible_series_horizons':sum(x['eligible'] for x in eligibility), 'excluded_series_horizons':sum(not x['eligible'] for x in eligibility), 'aggregate_forecast_weighted':aggregate}, indent=2, sort_keys=True) + '\n')
    return out


if __name__ == '__main__':
    print(run())
