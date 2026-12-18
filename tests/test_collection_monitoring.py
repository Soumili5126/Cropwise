from datetime import datetime, timezone, timedelta
import json
from types import SimpleNamespace

from ml_engine.research.controlled_acquisition import acquire
from ml_engine.research.collection_monitoring import collection_report, verify_archive


class Client:
    config = SimpleNamespace(resource_id='test')
    def __init__(self, rows): self.rows = rows
    def iter_pages(self, filters, page_size, max_pages):
        yield {'status':'ok', 'records':self.rows}


def row(**changes):
    result = dict(State='West Bengal', District='Nadia', Commodity='Onion', Market='M', Variety='V', Grade='A', Arrival_Date='01/01/2020', Min_Price='1', Modal_Price='2', Max_Price='3')
    result.update(changes)
    return result


def test_dry_run_metadata_and_unique_id(tmp_path):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    kwargs = dict(state='West Bengal', district='Nadia', commodity='Onion', clock=lambda:now, archive=tmp_path/'absent')
    a = acquire(Client([row()]), **kwargs)
    b = acquire(Client([row()]), **kwargs)
    assert a['run_id'] != b['run_id'] and not (tmp_path/'absent').exists()
    page = a['page_details'][0]
    assert page['retrieval_at_utc'] and len(page['sha256']) == 64 and len(page['record_fingerprints'][0]) == 64
    assert page['exact_series'][0]['Grade'] == 'A' and a['completion_status'] == 'complete'


def test_versions_and_verification(tmp_path):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    def run(name, rows, when):
        return acquire(Client(rows), state='West Bengal', district='Nadia', commodity='Onion', dry_run=False, confirm_write=True, archive=tmp_path, run_id=name, clock=lambda:when)
    run('a', [row(),row()], now)
    original = (tmp_path/'a'/'observations.jsonl').read_bytes()
    run('b', [row(),row(Modal_Price='3'),row(Extra='x'),row(Grade='B')], now+timedelta(days=1))
    runs, versions, series, checks, readiness = collection_report(tmp_path)
    assert all(c['status']=='pass' for c in checks)
    assert [v['classification'] for v in versions] == ['new','identical','identical','revised_values','source_metadata_changed','new']
    assert versions[0]['first_collection_at_utc'] == versions[2]['first_collection_at_utc']
    assert len(series)==2 and series[0]['archived_occurrences']==5
    assert all(r['future_research_eligibility']=='not qualified' for r in readiness)
    assert (tmp_path/'a'/'observations.jsonl').read_bytes() == original
    path = tmp_path/'a'/'page_000000.json'
    path.write_text('{}')
    assert verify_archive(tmp_path)[0]['status']=='fail'


def test_partial_archive_is_reported(tmp_path):
    (tmp_path/'partial').mkdir()
    assert verify_archive(tmp_path)[0]['status']=='fail'
    assert collection_report(tmp_path)[0][0]['status'] == 'unverified'


def test_isolation_inventory_detects_changes_without_writing(tmp_path):
    from ml_engine.research.isolation_inventory import inventory
    path = tmp_path/'backend'/'db.sqlite3'
    path.parent.mkdir()
    path.write_bytes(b'before')
    first = inventory(tmp_path)
    assert path.read_bytes() == b'before'
    path.write_bytes(b'after')
    assert first['backend/db.sqlite3'] != inventory(tmp_path)['backend/db.sqlite3']


def test_page_limit_fails_without_archiving(tmp_path):
    import pytest
    from ml_engine.data_collection.api_client import DataGovAPIClient
    from ml_engine.data_collection.exceptions import DataGovAPIError
    class FullClient(DataGovAPIClient):
        def __init__(self): self.config = SimpleNamespace(resource_id='test', page_size=1)
        def fetch_page(self, offset, limit, filters=None): return {'records':[row()]}
    with pytest.raises(DataGovAPIError, match='safety limit'):
        acquire(FullClient(), state='West Bengal', district='Nadia', commodity='Onion', page_size=1, max_pages=1, archive=tmp_path/'archive')
    assert not (tmp_path/'archive').exists()
