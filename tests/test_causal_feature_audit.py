from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import pytest
from ml_engine.research.causal_feature_audit import available_at_issue, post_holdout_targets, sha256, features


def test_timestamp_cutoff_and_mapping_are_fail_closed():
    issue = datetime(2026, 1, 2, tzinfo=timezone.utc)
    assert available_at_issue(issue, issue, mapping_verified=True)
    assert not available_at_issue(issue + timedelta(seconds=1), issue, mapping_verified=True)
    assert not available_at_issue(None, issue, mapping_verified=True)
    assert not available_at_issue(issue.replace(tzinfo=None), issue, mapping_verified=True)
    assert not available_at_issue(issue, issue, mapping_verified=False)
    assert not available_at_issue(issue, issue, mapping_verified=True, unit_verified=False)


def test_exact_targets_after_old_holdout_and_no_imputation():
    from datetime import date
    rows=[{'date':date(2026,1,d),'price':100+d} for d in (1,2,4,5)]
    pairs = post_holdout_targets(rows, 1, date(2026,1,2))
    assert [(a.day,b.day) for a,b in pairs] == [(4,5)]
    assert post_holdout_targets(rows, 7, date(2026,1,2)) == []
    with pytest.raises(ValueError): post_holdout_targets(rows+[rows[0]], 1, date(2026,1,2))


def test_price_and_external_features_fail_closed():
    table={r['feature']:r for r in features()}
    assert table['calendar_weekday_month']['status'] == 'conditionally_eligible'
    assert all(table[k]['status']=='not_qualified' for k in ('lagged_modal_price','rolling_price_statistics','market_arrivals','weather_forecasts','other_market_prices'))


def test_hash_tracks_bytes(tmp_path):
    p=tmp_path/'a';p.write_text('a');one=sha256(p);p.write_text('b');assert one!=sha256(p)


def test_audit_does_not_run_models_or_touch_production():
    root=Path(__file__).resolve().parents[1]
    config=json.loads((root/'research/west_bengal/stage_3_3/config.json').read_text())
    assert config['forecast_results']=='not_run'
    assert config['final_holdout_start'] is None
    assert 'No Stage 3.1' in config['old_holdout_policy']
