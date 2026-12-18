from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import pytest
from ml_engine.research.collection_progress import report, utc_date
from ml_engine.research.controlled_acquisition import acquire

class Client:
    config=SimpleNamespace(resource_id='r')
    def __init__(self, rows): self.rows=rows
    def iter_pages(self, filters, page_size, max_pages): yield {'records':self.rows}

def row(d, **changes):
    r={'State':'West Bengal','District':'Nadia','Commodity':'Onion','Market':'M','Variety':'V','Grade':'G','Arrival_Date':d,'Min_Price':1,'Modal_Price':2,'Max_Price':3};r.update(changes);return r

def test_utc_dates_are_not_run_counts_and_gaps_are_not_filled(tmp_path):
    now=datetime(2026,1,1,tzinfo=timezone.utc)
    def run(name, rows, dt):
        acquire(Client(rows),state='West Bengal',district='Nadia',commodity='Onion',dry_run=False,confirm_write=True,archive=tmp_path,run_id=name,clock=lambda:dt)
    run('a',[row('01/01/2020'),row('02/01/2020'),row('08/01/2020')],now)
    run('b',[row('01/01/2020')],now+timedelta(hours=1))
    run('c',[row('01/01/2020'),row('01/01/2020',Grade='other')],now+timedelta(days=1))
    runs, versions, series, checks, quality, readiness=report(tmp_path)
    s=next(x for x in series if x['grade']=='G')
    assert s['acquisition_runs']==3 and s['distinct_utc_acquisition_dates']==2
    assert s['distinct_valid_observation_dates']==3 and s['identical']==2
    assert s['one_day_exact_pairs']==1 and s['seven_day_exact_pairs']==1
    assert s['missing_calendar_dates_count']==5 and '2020-01-03' in s['missing_calendar_dates']
    assert len(series)==2 and not s['future_evaluation_eligible']
    assert all(x['unit_verification']=='unverified for this API resource' for x in readiness)

def test_utc_day_requires_zone():
    assert utc_date('2026-01-02T01:00:00+05:30')=='2026-01-01'
    with pytest.raises(ValueError): utc_date('2026-01-01T12:00:00')

def test_incomplete_archive_fails_closed(tmp_path):
    (tmp_path/'partial').mkdir()
    runs,versions,series,checks,quality,readiness=report(tmp_path)
    assert checks[0]['status']=='fail' and not series and not readiness
