"""Generate a read-only historical timestamp readiness inventory."""
from __future__ import annotations
from collections import Counter, defaultdict
from datetime import date
import json
import os
from pathlib import Path
import sys
import pandas as pd

from ml_engine.research.issue_time_capture import ARCHIVE, _read_prior

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'research/west_bengal/stage_3_4'


def build_readiness(*, project_root=ROOT, as_of=None, archive=None):
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'backend.config.settings')
    sys.path.insert(0, str(Path(project_root) / 'backend'))
    import django
    django.setup()
    from predictions.research_observations import load_research_dataset
    as_of = as_of or date.today()
    eligibility = pd.read_csv(Path(project_root)/'research/west_bengal/stage_3_3/eligibility.csv')
    previously_evaluated = {(r.district, r.market, r.variety, r.grade) for r in eligibility.itertuples()}
    captured = defaultdict(set)
    archive = Path(archive or ARCHIVE)
    if archive.exists():
        _read_prior(archive)  # fail closed if any completed capture does not verify
        for manifest in sorted(archive.glob('*/manifest.json')):
            for line in (manifest.parent/'observations.jsonl').read_text(encoding='utf-8').splitlines():
                item = json.loads(line)
                captured[(item['district'], item['market'], item['variety'], item['grade'])].add(item['source_record_sha256'])
    result=[]
    for district in ('Nadia','Hooghly','Purba Bardhaman'):
        dataset=load_research_dataset(district, project_root=Path(project_root))
        grouped=defaultdict(list)
        for r in dataset['observations']:
            grouped[(r['_market'],r['_variety'],r['grade'])].append(r)
        for (market,variety,grade), rows in sorted(grouped.items(), key=lambda x: tuple(str(y or '') for y in x[0])):
            observed_dates=[r['observation_date'] for r in rows if r['observation_date'] and r['observation_date']<=as_of]
            latest=max(observed_dates) if observed_dates else None
            days=(as_of-latest).days if latest else None
            key=(district,market,variety,grade)
            result.append({'state':'West Bengal','district':district,'commodity':'onion','market':market,'variety':variety,'grade':grade,'research_only':True,'stage31_research_evaluated':key in previously_evaluated,'historical_exact_deduplicated_observation_count':len(rows),'historical_publication_timestamp_count':0,'historical_revision_timestamp_count':0,'historical_first_collection_timestamp_count':0,'historical_timestamp_scope':'not attributed per record; acquisition manifests do not establish original publication','local_new_archive_exact_version_count':len(captured[key]),'latest_observation_date':latest.isoformat() if latest else None,'days_since_latest':days,'freshness':'unknown' if days is None else 'fresh' if days <= 30 else 'stale','historical_issue_time_qualified':False,'missing_metadata':'original publication/revision times; per-record first collection and issue-time snapshots','forecast_readiness':'not_qualified'})
    return result


def write_report(output=OUTPUT, *, as_of=None, archive=None):
    rows = build_readiness(as_of=as_of, archive=archive)
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    path=out/'series_timestamp_readiness.csv'
    if path.exists(): raise FileExistsError('Readiness report already exists; choose a new output directory')
    pd.DataFrame(rows).to_csv(path,index=False)
    return path

if __name__ == '__main__': print(write_report())
