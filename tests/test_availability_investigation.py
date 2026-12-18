from datetime import datetime, timezone
from types import SimpleNamespace
import json
from ml_engine.data_collection.config import APIConfig
from ml_engine.research.controlled_acquisition import ControlledDataGovClient, acquire
from ml_engine.research.availability_investigation import ObservedSession, query, analyse

class Response:
    ok=True; status_code=200; headers={'Content-Type':'application/json'}
    def __init__(self,payload): self.payload=payload
    def json(self): return self.payload
class Session:
    def __init__(self,payload): self.payload=payload; self.calls=[]
    def get(self,url,**kwargs): self.calls.append(kwargs);return Response(self.payload)

def row(day='01/01/2020',**changes):
    x={'State':'West Bengal','District':'Nadia','Commodity':'Onion','Market':'M','Variety':'V','Grade':'A','Arrival_Date':day,'Min_Price':1,'Modal_Price':2,'Max_Price':3};x.update(changes);return x

class CaptureClient:
    config=SimpleNamespace(resource_id='resource')
    def iter_pages(self,filters,page_size,max_pages):yield {'records':[row()]}


def test_empty_response_http_query_and_secret_redaction():
    session=Session({'status':'ok','records':[],'total':0,'offset':0})
    c=ControlledDataGovClient(APIConfig(api_key='SECRET',resource_id='resource',max_retries=0),session=ObservedSession(session))
    meta,rows=query(c,{'state':'West Bengal','district':'Nadia','commodity':'Onion','arrival_date':'2026-12-15'},label='x')
    assert rows==[] and meta['pagination_complete'] and meta['http_attempts'][0]['http_status']==200
    assert meta['request_parameters']['filters[Arrival_Date]']=='2026-12-15'
    assert 'SECRET' not in json.dumps(meta) and meta['result']=='success'
    assert session.calls[0]['params']['api-key']=='SECRET'


def test_error_and_bounded_pagination():
    c=ControlledDataGovClient(APIConfig(api_key='SECRET',max_retries=0),session=ObservedSession(Session({'status':'error','records':[]})))
    meta,_=query(c,{'state':'West Bengal','district':'Nadia','commodity':'Onion'},label='bad')
    assert meta['result']=='error' and not meta['pagination_complete'] and 'SECRET' not in json.dumps(meta)
    c=ControlledDataGovClient(APIConfig(api_key='SECRET',max_retries=0),session=ObservedSession(Session({'status':'ok','records':[row()]*25,'total':100,'offset':0})))
    meta,_=query(c,{'state':'West Bengal','district':'Nadia','commodity':'Onion'},label='full')
    assert not meta['pagination_complete'] and meta['records_returned']==25


def test_newer_detection_exact_identity_and_no_write(tmp_path):
    archive=tmp_path/'archive'
    acquire(CaptureClient(),state='West Bengal',district='Nadia',commodity='Onion',dry_run=False,confirm_write=True,archive=archive,run_id='a',clock=lambda:datetime(2026,1,1,tzinfo=timezone.utc))
    before={p:p.read_bytes() for p in archive.rglob('*') if p.is_file()}
    m={'query':'x','source_id':'resource'}
    availability,candidates,quality=analyse([(m,[row(),row('02/01/2020'),row('02/01/2020',Grade='B'),row(Modal_Price=3)])],archive)
    assert len(candidates)==1 and candidates[0]['observation_date']=='2020-01-02'
    assert availability[0]['identical_returned']==1 and availability[0]['newer_found']
    assert quality[0]['conflicting_modal_keys']==1
    assert before=={p:p.read_bytes() for p in archive.rglob('*') if p.is_file()}
