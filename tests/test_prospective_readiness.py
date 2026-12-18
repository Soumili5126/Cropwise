from datetime import datetime, timezone, timedelta
from types import SimpleNamespace

from ml_engine.research.controlled_acquisition import acquire
from ml_engine.research.prospective_readiness import build


class Client:
    config=SimpleNamespace(resource_id='resource')
    def __init__(self, rows): self.rows=rows
    def iter_pages(self, filters, page_size, max_pages): yield {'status':'ok','records':self.rows}


def row(day, **kwargs):
    d=dict(State='West Bengal', District='Nadia', Commodity='Onion', Market='A', Variety='V', Grade='A', Arrival_Date=day, Min_Price=90, Modal_Price=100, Max_Price=110)
    d.update(kwargs); return d


def test_exact_pairs_duplicates_grades_and_quality(tmp_path):
    now=datetime(2026,1,1,tzinfo=timezone.utc)
    def capture(name, rows, offset):
        acquire(Client(rows),state='West Bengal',district='Nadia',commodity='Onion',archive=tmp_path,dry_run=False,confirm_write=True,run_id=name,clock=lambda:now+timedelta(days=offset))
    capture('a',[row('01/01/2020'),row('02/01/2020'),row('08/01/2020'),row('02/01/2020',Grade='B'),row('invalid',Modal_Price=0)],0)
    capture('b',[row('01/01/2020'),row('01/01/2020',Modal_Price=105),row('02/01/2020',Note='changed')],1)
    runs, versions, series, checks, quality, ready=build(tmp_path)
    assert all(c['status']=='pass' for c in checks)
    assert len(series)==2 and len(ready)==4
    a=[r for r in ready if r['grade']=='A']
    assert {r['horizon_days']:r['valid_exact_target_pairs'] for r in a}=={1:0,7:0}
    assert not any(r['future_evaluation_eligible'] for r in ready)
    q=next(r for r in quality if r['grade']=='A')
    assert q['invalid_date_versions']==1 and q['invalid_nonpositive_price_fields']==1 and q['conflicting_modal_dates']==1
    assert q['repeated_identical_occurrences']==1
    assert [v['classification'] for v in versions[-3:]]==['identical','revised_values','source_metadata_changed']


def test_valid_exact_pairs_and_corruption(tmp_path):
    now=datetime(2026,1,1,tzinfo=timezone.utc)
    acquire(Client([row('01/01/2020'),row('02/01/2020'),row('08/01/2020')]),state='West Bengal',district='Nadia',commodity='Onion',archive=tmp_path,dry_run=False,confirm_write=True,run_id='a',clock=lambda:now)
    *_, readiness=build(tmp_path)
    assert {r['horizon_days']:r['valid_exact_target_pairs'] for r in readiness}=={1:1,7:1}
    (tmp_path/'a'/'page_000000.json').write_text('{}')
    runs, versions, progress, checks, quality, readiness=build(tmp_path)
    assert checks[0]['status']=='fail' and not readiness and not progress
