from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace
import pytest
from ml_engine.research.controlled_acquisition import acquire, inspect_archive


class Client:
    config=SimpleNamespace(resource_id='resource-id')
    def __init__(self,pages,fail=False): self.pages=pages;self.fail=fail
    def iter_pages(self,filters,page_size,max_pages=100):
        for p in self.pages: yield {'records':p}
        if self.fail: raise TimeoutError('not persisted')


def row(**changes):
    d={'State':'West Bengal','District':'Nadia','Commodity':'Onion','Market':'M','Variety':'V','Grade':'FAQ','Arrival_Date':'01/01/2020','Min_Price':'90','Modal_Price':'100','Max_Price':'110'};d.update(changes);return d


def test_dry_run_and_confirmation(tmp_path):
    c=Client([[row()]])
    result=acquire(c,state='West Bengal',district='Nadia',commodity='Onion',archive=tmp_path/'archive')
    assert result['records']==1 and not (tmp_path/'archive').exists()
    with pytest.raises(ValueError,match='confirmation'):
        acquire(c,state='West Bengal',district='Nadia',commodity='Onion',dry_run=False,archive=tmp_path/'archive')
    assert not (tmp_path/'archive').exists()


def test_version_classification_and_grade_separation(tmp_path):
    now=datetime(2026,12,15,tzinfo=timezone.utc)
    def run(id,rows,dt): return acquire(Client([rows]),state='West Bengal',district='Nadia',commodity='Onion',dry_run=False,confirm_write=True,archive=tmp_path,clock=lambda:dt,run_id=id)
    run('a',[row(),row()],now)
    run('b',[row(),row(Modal_Price='105'),row(Extra='new'),row(Grade='Other')],now+timedelta(days=1))
    runs,versions,series=inspect_archive(tmp_path)
    assert [v['classification'] for v in versions]==['new','identical','identical','revised_values','source_metadata_changed','new']
    assert len(series)==2 and not any(s['issue_time_research_eligible'] for s in series)
    assert runs[1]['revised_values']==1
    assert all(v['source_publication_at_utc'] is None and v['source_revision_at_utc'] is None for v in versions)
    assert all(v['page_id'] for v in versions)


def test_partial_and_record_limit(tmp_path):
    now=datetime(2026,12,15,tzinfo=timezone.utc)
    with pytest.raises(TimeoutError):
        acquire(Client([[row()]],fail=True),state='West Bengal',district='Nadia',commodity='Onion',dry_run=False,confirm_write=True,archive=tmp_path,clock=lambda:now,run_id='failure')
    runs,versions,series=inspect_archive(tmp_path)
    assert runs[0]['status']=='partial' and versions==[] and series==[]
    with pytest.raises(ValueError,match='limit'):
        acquire(Client([[row(),row()]]),state='West Bengal',district='Nadia',commodity='Onion',max_records=1,archive=tmp_path/'dry')
    assert not (tmp_path/'dry').exists()


def test_missing_grade_is_not_merged(tmp_path):
    now=datetime(2026,12,15,tzinfo=timezone.utc)
    acquire(Client([[row(Grade=None),row(Grade='FAQ')]]),state='West Bengal',district='Nadia',commodity='Onion',dry_run=False,confirm_write=True,archive=tmp_path,clock=lambda:now,run_id='a')
    runs,versions,series=inspect_archive(tmp_path)
    assert [v['classification'] for v in versions]==['identity_incomplete','new']
    assert len(series)==2


def test_retry_delay_timeout_and_page_size():
    import requests
    from ml_engine.data_collection.config import APIConfig
    from ml_engine.research.controlled_acquisition import ControlledDataGovClient
    class Response:
        status_code=200;ok=True;headers={}
        def json(self): return {'status':'ok','records':[]}
    class Session:
        def __init__(self): self.calls=[]
        def get(self,url,**kwargs):
            self.calls.append(kwargs)
            if len(self.calls)==1: raise requests.Timeout('sensitive URL')
            return Response()
    session=Session(); sleeps=[]
    config=APIConfig(api_key='test',timeout_seconds=7,page_size=5,max_retries=1)
    client=ControlledDataGovClient(config,retry_delay=2,session=session,sleep=sleeps.append)
    pages=list(client.iter_pages(filters={'district':'Nadia'},page_size=5))
    assert len(pages)==1 and sleeps==[2]
    assert session.calls[0]['timeout']==7 and session.calls[0]['params']['limit']==5


def test_interrupted_and_empty_archive_reporting(tmp_path):
    from ml_engine.research.controlled_acquisition import write_monitoring
    archive=tmp_path/'archive'; (archive/'interrupted').mkdir(parents=True)
    runs, versions, series=inspect_archive(archive)
    assert runs[0]['status']=='interrupted' and versions==[] and series==[]
    output=tmp_path/'report';write_monitoring(output,archive)
    assert 'interrupted' in (output/'acquisition_runs.csv').read_text()
    assert 'interrupted_runs' in (output/'source_metadata_coverage.csv').read_text()


def test_run_id_cannot_escape_or_relabel_existing_run(tmp_path):
    now=datetime(2026,12,15,tzinfo=timezone.utc)
    kwargs=dict(state='West Bengal',district='Nadia',commodity='Onion',dry_run=False,confirm_write=True,archive=tmp_path/'archive',clock=lambda:now)
    with pytest.raises(ValueError,match='Invalid run ID'):
        acquire(Client([[row()]]),run_id='../outside',**kwargs)
    assert not (tmp_path/'outside').exists()
    acquire(Client([[row()]]),run_id='existing',**kwargs)
    before=(tmp_path/'archive'/'existing'/'manifest.json').read_bytes()
    with pytest.raises(FileExistsError): acquire(Client([[row()]]),run_id='existing',**kwargs)
    assert (tmp_path/'archive'/'existing'/'manifest.json').read_bytes()==before


def test_exact_arrival_date_filter_is_forwarded_and_checked(tmp_path):
    class FilterClient(Client):
        def iter_pages(self, filters, page_size, max_pages=100):
            assert filters['arrival_date']=='2020-01-01'
            yield {'records':[row()]}
    result=acquire(FilterClient([]),state='West Bengal',district='Nadia',commodity='Onion',arrival_date='2020-01-01',archive=tmp_path/'no-write')
    assert result['records']==1 and not (tmp_path/'no-write').exists()
    class WrongDate(Client):
        def iter_pages(self, filters, page_size, max_pages=100): yield {'records':[row(Arrival_Date='02/01/2020')]}
    with pytest.raises(ValueError,match='exact arrival date'):
        acquire(WrongDate([]),state='West Bengal',district='Nadia',commodity='Onion',arrival_date='2020-01-01')
    with pytest.raises(ValueError,match='YYYY-MM-DD'):
        acquire(FilterClient([]),state='West Bengal',district='Nadia',commodity='Onion',arrival_date='01-01-2020')
