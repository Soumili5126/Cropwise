from datetime import datetime, timezone
from types import SimpleNamespace
from ml_engine.research.controlled_acquisition import acquire
from ml_engine.research.qualification_report import qualification, write

class Client:
    config=SimpleNamespace(resource_id='test')
    def iter_pages(self, filters, page_size, max_pages):
        for day in ('01/01/2020','02/01/2020','08/01/2020'):
            yield {'records':[{'State':'West Bengal','District':'Nadia','Commodity':'Onion','Market':'M','Variety':'V','Grade':'G','Arrival_Date':day,'Min_Price':1,'Modal_Price':2,'Max_Price':3}]}

def test_qualification_preserves_unknown_units_and_time(tmp_path):
    archive=tmp_path/'archive'
    acquire(Client(),state='West Bengal',district='Nadia',commodity='Onion',dry_run=False,confirm_write=True,archive=archive,run_id='run',clock=lambda:datetime(2026,1,1,tzinfo=timezone.utc))
    runs,versions,series,checks,quality,readiness=qualification(archive)
    assert checks[0]['status']=='pass'
    assert {x['horizon_days']:x['valid_exact_target_pairs'] for x in readiness}=={1:1,7:1}
    assert all(x['unit_verification'].startswith('unverified') and not x['future_evaluation_eligible'] and x['historical_availability']=='not established' for x in readiness)
    assert all(x['source_publication_at_utc'] is None and x['source_revision_at_utc'] is None for x in versions)
    report=tmp_path/'report';write(report,archive)
    assert (report/'future_evaluation_readiness.csv').is_file()
    assert len(list((archive/'run').glob('manifest.json')))==1


def test_incomplete_capture_cannot_qualify(tmp_path):
    (tmp_path/'partial').mkdir()
    runs,versions,series,checks,quality,readiness=qualification(tmp_path)
    assert checks[0]['status']=='fail' and not readiness
