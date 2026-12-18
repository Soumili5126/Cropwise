from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace
import pytest
from ml_engine.research.issue_time_capture import capture, issue_time_available


class Client:
    config=SimpleNamespace(resource_id='resource-1')
    def __init__(self, rows): self.rows=rows
    def iter_pages(self, filters):
        assert filters == {'state':'West Bengal','district':'Nadia','commodity':'Onion'}
        yield {'records':self.rows}


def row(**changes):
    data={'State':'West Bengal','District':'Nadia','Commodity':'Onion','Market':'M','Variety':'V','Grade':'FAQ','Arrival_Date':'01/01/2020','Modal_Price':'100'}
    return {**data,**changes}


def load(path):
    return [json.loads(x) for x in (path/'observations.jsonl').read_text().splitlines()]


def test_capture_never_fabricates_historical_availability(tmp_path):
    now=datetime(2026,12,15,tzinfo=timezone.utc)
    path=capture(Client([row()]),state='West Bengal',district='Nadia',commodity='Onion',archive=tmp_path,clock=lambda:now,run_id='one')
    item=load(path)[0]
    assert item['source_observation_date']=='2020-01-01'
    assert item['source_publication_at_utc'] is None and item['source_revision_at_utc'] is None
    assert item['first_collection_at_utc']==now.isoformat()
    assert not issue_time_available(item,datetime(2020,1,2,tzinfo=timezone.utc),snapshot_verified=True)
    assert issue_time_available(item,now,snapshot_verified=True)
    assert not issue_time_available(item,now)
    with pytest.raises(ValueError): issue_time_available(item,datetime(2026,1,1))


def test_version_first_seen_and_grade_identity(tmp_path):
    first=datetime(2026,12,15,tzinfo=timezone.utc); second=first+timedelta(days=1)
    a=capture(Client([row(),row(Grade='Other')]),state='West Bengal',district='Nadia',commodity='Onion',archive=tmp_path,clock=lambda:first,run_id='a')
    b=capture(Client([row(),row(Modal_Price='101')]),state='West Bengal',district='Nadia',commodity='Onion',archive=tmp_path,clock=lambda:second,run_id='b')
    aa,bb=load(a),load(b)
    assert aa[0]['source_record_sha256'] != aa[1]['source_record_sha256']
    assert bb[0]['first_collection_at_utc']==first.isoformat()
    assert bb[1]['first_collection_at_utc']==second.isoformat()
    assert bb[0]['retrieval_at_utc']==second.isoformat()


def test_tampered_snapshot_prevents_new_capture(tmp_path):
    now=datetime(2026,12,15,tzinfo=timezone.utc)
    p=capture(Client([row()]),state='West Bengal',district='Nadia',commodity='Onion',archive=tmp_path,clock=lambda:now,run_id='a')
    (p/'page_000000.json').write_text('{}')
    with pytest.raises(ValueError,match='hash mismatch'):
        capture(Client([row()]),state='West Bengal',district='Nadia',commodity='Onion',archive=tmp_path,clock=lambda:now,run_id='b')


def test_scope_and_missing_timestamp_are_not_assumed(tmp_path):
    now=datetime(2026,12,15,tzinfo=timezone.utc)
    with pytest.raises(ValueError,match='outside requested scope'):
        capture(Client([row(District='Hooghly')]),state='West Bengal',district='Nadia',commodity='Onion',archive=tmp_path,clock=lambda:now,run_id='bad')
    assert not issue_time_available({'snapshot_verified':True},now)
