from pathlib import Path
import pandas as pd
import pytest
from ml_engine.research.district_robustness import calculate, comparisons, sensitivity_pairs, hashfile, validate_forecasts


def fixture():
    rows=[]
    for window in (1,2,3):
        for model, prediction in [('persistence',100),('xgboost',105),('seasonal_7_day',110),('training_median',90)]:
            rows.append(dict(district='Nadia',commodity='onion',market='M',variety='V',grade='FAQ',horizon_days=1,split='validation',window=window,model=model,origin_date=f'2020-01-0{window}',target_date=f'2020-01-0{window+1}',actual=110,origin_price=100,predicted=prediction,large_change=True))
    return pd.DataFrame(rows)


def test_reproduce_metrics_and_reject_tampering():
    f=fixture(); dimensions=['district','commodity','market','variety','grade','horizon_days','split','model']; r=[]
    for key,g in f.groupby(dimensions): r.append({**dict(zip(dimensions,key)),**calculate(g)})
    pooled=[]
    for model,g in f.groupby('model'): pooled.append(dict(horizon_days=1,split='validation',model=model,**calculate(g)))
    summary={'aggregate_forecast_weighted':pooled}; reported=pd.DataFrame(r)
    assert validate_forecasts(f,reported,summary)['series_metric_rows_verified']==4
    f.loc[0,'predicted']=999
    with pytest.raises(ValueError,match='mismatch'): validate_forecasts(f,reported,summary)


def test_series_window_and_large_change():
    f=fixture(); out=comparisons(f,['district','market','variety','grade','horizon_days','split','window'])
    assert len(out)==3 and set(out.best_model)=={'seasonal_7_day'}
    assert len(comparisons(f[f.large_change],['district','market','variety','grade','horizon_days','split']))==1
    assert comparisons(f,['window']).to_csv(index=False)==comparisons(f,['window']).to_csv(index=False)


def test_sensitivity_exact_dates_without_imputation():
    obs=[{'date':pd.Timestamp(f'2020-01-{x:02d}'),'price':100+x} for x in [1,2,8,9,10]]
    rows=sensitivity_pairs(obs,pd.Timestamp('2020-01-01'),pd.Timestamp('2020-01-09'),1)
    assert [r['origin_date'] for r in rows] == ['2020-01-01','2020-01-08','2020-01-09']
    assert [r['has_prior7'] for r in rows] == [False,True,True]


def test_hash_is_content_sensitive(tmp_path):
    path=tmp_path/'data';path.write_text('a'); old=hashfile(path);path.write_text('b');assert old!=hashfile(path)
