"""Manual, opt-in acquisition and read-only monitoring for Stage 3.5."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from uuid import uuid4

from ml_engine.data_collection.api_client import DataGovAPIClient
from ml_engine.data_collection.config import APIConfig
from ml_engine.data_collection.exceptions import DataGovAPIError, AuthenticationError, InvalidResponseError
from ml_engine.research.issue_time_capture import capture, digest, _read_prior, utc_text, normalize_observation_date

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'research/west_bengal/stage_3_5/captures'
IDENTITY = ('State', 'District', 'Commodity', 'Market', 'Variety', 'Grade', 'Arrival_Date')
PRICES = ('Min_Price', 'Modal_Price', 'Max_Price')


class ControlledDataGovClient(DataGovAPIClient):
    """Use existing request and validation logic with a fixed bounded retry delay."""
    def __init__(self, config, *, retry_delay=1.0, session=None, sleep=time.sleep):
        if retry_delay < 0 or retry_delay > 30: raise ValueError('Retry delay must be between 0 and 30 seconds')
        self.retry_limit, self.retry_delay, self.sleep = config.max_retries, retry_delay, sleep
        super().__init__(replace(config, max_retries=0), session=session)

    def fetch_page(self, offset, limit, filters=None):
        for attempt in range(self.retry_limit + 1):
            try:
                return super().fetch_page(offset, limit, filters)
            except (AuthenticationError, InvalidResponseError):
                raise
            except DataGovAPIError as exc:
                if attempt >= self.retry_limit or 'after retries' not in str(exc): raise
                self.sleep(self.retry_delay)


class BoundedClient:
    """Reuse DataGov pagination; reject rather than silently truncate an acquisition."""
    def __init__(self, client, *, page_size, max_records, max_pages=100, arrival_date=None):
        if page_size < 1 or max_records < 1 or max_pages < 1: raise ValueError('Positive page size, page limit and record limit required')
        self.client, self.config, self.page_size, self.max_records, self.max_pages, self.arrival_date = client, client.config, page_size, max_records, max_pages, arrival_date

    def iter_pages(self, filters):
        count = 0
        if self.arrival_date: filters = {**filters, 'arrival_date':self.arrival_date}
        for page in self.client.iter_pages(filters=filters, page_size=self.page_size, max_pages=self.max_pages):
            rows = page.get('records')
            if not isinstance(rows, list): raise ValueError('Invalid records')
            if self.arrival_date and any(not isinstance(row,dict) or normalize_observation_date(row.get('Arrival_Date')) != self.arrival_date for row in rows): raise ValueError('Source records do not match requested exact arrival date')
            count += len(rows)
            if count > self.max_records: raise ValueError('Record limit exceeded; acquisition incomplete')
            yield page


def acquire(client, *, state, district, commodity, page_size=100, max_records=1000, max_pages=100, arrival_date=None, dry_run=True, confirm_write=False, archive=ARCHIVE, clock=None, run_id=None):
    """Dry-run does not write; an explicit confirmation is required to persist."""
    if not all(isinstance(v,str) and v.strip() for v in (state,district,commodity)): raise ValueError('State, district and commodity are required')
    if arrival_date:
        try: datetime.strptime(arrival_date, '%Y-%m-%d')
        except ValueError as exc: raise ValueError('arrival_date must be YYYY-MM-DD') from exc
    bounded = BoundedClient(client, page_size=page_size, max_records=max_records, max_pages=max_pages, arrival_date=arrival_date)
    filters = {'state':state, 'district':district, 'commodity':commodity}
    clock = clock or (lambda: datetime.now(timezone.utc))
    now = clock()
    run_id = run_id or now.astimezone(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid4().hex
    if not run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in run_id): raise ValueError('Invalid run ID')
    source_id = str(getattr(client.config, 'resource_id', '') or '')
    if not source_id: raise ValueError('Source resource identifier is required')
    if dry_run:
        pages = records = 0; details = []
        for page in bounded.iter_pages(filters):
            retrieved = utc_text(clock())
            for row in page['records']:
                if not isinstance(row,dict) or any(str(row.get(k,'')).casefold()!=v.casefold() for k,v in (('State',state),('District',district),('Commodity',commodity))): raise ValueError('Malformed or out-of-scope source record')
            pages += 1; records += len(page['records'])
            details.append({'page_number':pages, 'retrieval_at_utc':retrieved, 'sha256':digest(page), 'records':len(page['records']), 'response_status':page.get('status', 'not_supplied'), 'record_fingerprints':[digest({'source_id':source_id,'record':row}) for row in page['records']], 'exact_series':[{k:row.get(k) for k in IDENTITY[:6]} for row in page['records']]})
        return {'status':'dry_run', 'completion_status':'complete', 'run_id':run_id, 'started_at_utc':utc_text(now), 'completed_at_utc':utc_text(clock()), 'source_id':source_id, 'pages':pages, 'records':records, 'page_details':details, 'archive_written':False}
    if not confirm_write: raise ValueError('Explicit confirmation required to write research archive')
    if (Path(archive) / run_id).exists(): raise FileExistsError('Run ID already exists')
    try:
        bundle = capture(bounded, state=state, district=district, commodity=commodity, archive=archive, clock=clock, run_id=run_id, query_parameters={**filters, 'arrival_date':arrival_date, 'page_size':page_size, 'max_records':max_records, 'max_pages':max_pages})
        manifest = json.loads((bundle/'manifest.json').read_text())
        return {'status':'complete','run_id':run_id,'archive_written':True,'pages':len(manifest['pages']),'records':manifest['observations'],'records_archived':manifest['observations'],'started_at_utc':manifest['capture_started_at_utc'],'completed_at_utc':manifest['capture_completed_at_utc']}
    except FileExistsError:
        raise
    except Exception as exc:
        # No credentials or arbitrary exception text is recorded. A directory
        # may not exist when validation fails before a run starts.
        bundle = Path(archive)/run_id
        if bundle.is_dir() and not (bundle/'manifest.json').exists():
            failure = {'status':'partial' if any(bundle.glob('page_*.json')) else 'failed', 'error_type':type(exc).__name__, 'observed_at_utc':utc_text(clock())}
            with (bundle/'failure.json').open('x',encoding='utf-8') as f: json.dump(failure,f,sort_keys=True)
        raise


def version_class(row, source_id, seen_versions, seen_keys):
    """Classify exact source rows without guessing missing identity or revisions."""
    version = digest({'source_id':source_id,'record':row})
    key = tuple(row.get(k) for k in IDENTITY)
    if version in seen_versions: return 'identical', version, key
    if any(v is None or not str(v).strip() for v in key): return 'identity_incomplete', version, key
    scoped_key = (source_id, key)
    if scoped_key not in seen_keys: return 'new', version, key
    values = tuple(row.get(k) for k in PRICES)
    if values not in seen_keys[scoped_key]: return 'revised_values', version, key
    return 'source_metadata_changed', version, key


def inspect_archive(archive=ARCHIVE, *, as_of=None, freshness_hours=48):
    """Read and verify complete runs; incomplete directories stay unqualified."""
    archive=Path(archive)
    as_of = as_of or datetime.now(timezone.utc)
    if as_of.utcoffset() is None or freshness_hours <= 0: raise ValueError('Timezone-aware as_of and positive freshness threshold required')
    if not archive.exists(): return [], [], []
    verified_first = _read_prior(archive)
    runs, versions, series = [], [], []
    seen_versions=set(); seen_keys=defaultdict(set); per_series=defaultdict(lambda: {'versions':set(),'records':set(),'dates':set(),'runs':set(),'first':[],'latest_retrieval':[]})
    completed=[]
    for d in archive.iterdir():
        if not d.is_dir(): continue
        manifest=d/'manifest.json'
        if manifest.is_file():
            data=json.loads(manifest.read_text()); completed.append((data['capture_started_at_utc'],d,data))
        else:
            failure=d/'failure.json'
            detail=json.loads(failure.read_text()) if failure.is_file() else {'status':'interrupted'}
            runs.append({'run_id':d.name,'status':detail['status'],'records':None,'new':None,'identical':None,'revised_values':None,'source_metadata_changed':None,'identity_incomplete':None,'latest_retrieval_at_utc':None})
    for _, directory, manifest in sorted(completed):
        records=[json.loads(line) for line in (directory/'observations.jsonl').read_text().splitlines()]
        page_map={p['file']:json.loads((directory/p['file']).read_text())['records'] for p in manifest['pages']}
        row_lookup={(p['sha256'],digest({'source_id':manifest['source_id'],'record':row})):row for p in manifest['pages'] for row in page_map[p['file']]}
        counts=Counter()
        for item in records:
            row=row_lookup[(item['snapshot_sha256'],item['source_record_sha256'])]
            status, version, key=version_class(row,manifest['source_id'],seen_versions,seen_keys)
            counts[status]+=1; seen_versions.add(version)
            if status != 'identity_incomplete': seen_keys[(manifest['source_id'],key)].add(tuple(row.get(k) for k in PRICES))
            exact=key[:6]; stat=per_series[exact];stat['versions'].add(version);stat['records'].add(key);stat['runs'].add(directory.name)
            if row.get('Arrival_Date'): stat['dates'].add(str(row['Arrival_Date']))
            stat['first'].append(verified_first[version]);stat['latest_retrieval'].append(item['retrieval_at_utc'])
            versions.append({'run_id':directory.name,'page_id':item.get('page_id'),'source_id':manifest['source_id'],'source_record_sha256':version,'snapshot_sha256':item['snapshot_sha256'],'classification':status,'state':key[0],'district':key[1],'commodity':key[2],'market':key[3],'variety':key[4],'grade':key[5],'observation_date_raw':key[6],'first_collection_at_utc':verified_first[version],'retrieval_at_utc':item['retrieval_at_utc'],'source_publication_at_utc':None,'source_revision_at_utc':None})
        runs.append({'run_id':directory.name,'status':'complete','records':len(records),'new':counts['new'],'identical':counts['identical'],'revised_values':counts['revised_values'],'source_metadata_changed':counts['source_metadata_changed'],'identity_incomplete':counts['identity_incomplete'],'latest_retrieval_at_utc':max((x['retrieval_at_utc'] for x in records),default=None)})
    for key, value in sorted(per_series.items(),key=lambda x:tuple(str(y or '') for y in x[0])):
        dates=[]
        from ml_engine.research.issue_time_capture import normalize_observation_date
        dates=sorted({parsed for d in value['dates'] if (parsed := normalize_observation_date(d))})
        latest=max(value['latest_retrieval']) if value['latest_retrieval'] else None
        age=(as_of-datetime.fromisoformat(latest)).total_seconds()/3600 if latest else None
        series.append({**dict(zip(('state','district','commodity','market','variety','grade'),key)), 'retained_versions':len(value['versions']),'unique_observation_keys':len(value['records']),'distinct_valid_observation_dates':len(dates),'acquisition_runs':len(value['runs']),'verified_publication_timestamps':0,'known_first_seen_versions':len(value['versions']),'earliest_observation_date':dates[0] if dates else None,'latest_observation_date':dates[-1] if dates else None,'earliest_first_seen_at_utc':min(value['first']) if value['first'] else None,'latest_first_seen_at_utc':max(value['first']) if value['first'] else None,'latest_retrieval_at_utc':latest,'retrieval_age_hours':age,'retrieval_freshness':'unknown' if age is None or age < 0 else 'fresh' if age <= freshness_hours else 'stale','missing_identity':any(v is None or not str(v).strip() for v in key),'issue_time_research_eligible':False,'reason':'Acquisition alone does not establish quality, sufficient prospectively captured history, or model evaluation readiness.'})
    return sorted(runs,key=lambda x:x['run_id']), versions, series


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--district',required=True);parser.add_argument('--commodity',required=True,choices=['Potato','Tomato','Onion']);parser.add_argument('--state',default='West Bengal')
    parser.add_argument('--page-size',type=int,default=100);parser.add_argument('--max-records',type=int,default=1000);parser.add_argument('--max-pages',type=int,default=100);parser.add_argument('--timeout',type=float,default=30);parser.add_argument('--retries',type=int,default=3);parser.add_argument('--retry-delay',type=float,default=1.0)
    parser.add_argument('--frequency-hours',type=float,default=24,help='Declared intended cadence only; no scheduler is installed')
    parser.add_argument('--arrival-date',help='Exact source arrival date YYYY-MM-DD; date ranges are unsupported')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run',action='store_true',help='Fetch and validate without writing an archive (default)')
    mode.add_argument('--confirm-write',action='store_true',help='Explicitly authorize writing a new research archive')
    args=parser.parse_args()
    if args.frequency_hours <= 0: parser.error('frequency-hours must be positive')
    config=replace(APIConfig.from_env(),timeout_seconds=args.timeout,page_size=args.page_size,max_retries=args.retries)
    result=acquire(ControlledDataGovClient(config,retry_delay=args.retry_delay),state=args.state,district=args.district,commodity=args.commodity,page_size=args.page_size,max_records=args.max_records,max_pages=args.max_pages,arrival_date=args.arrival_date,dry_run=not args.confirm_write,confirm_write=args.confirm_write)
    result['declared_frequency_hours'] = args.frequency_hours
    print(json.dumps(result,sort_keys=True))

if __name__ == '__main__': main()


def write_monitoring(output, archive=ARCHIVE):
    """Write a new report directory without modifying the capture archive."""
    import csv
    runs, versions, series = inspect_archive(archive)
    target = Path(output)
    target.mkdir(parents=True, exist_ok=False)
    schemas = {
        'acquisition_runs.csv': ['run_id','status','records','new','identical','revised_values','source_metadata_changed','identity_incomplete','latest_retrieval_at_utc'],
        'record_version_summary.csv': ['run_id','page_id','source_id','source_record_sha256','snapshot_sha256','classification','state','district','commodity','market','variety','grade','observation_date_raw','first_collection_at_utc','retrieval_at_utc','source_publication_at_utc','source_revision_at_utc'],
        'series_acquisition_readiness.csv': ['state','district','commodity','market','variety','grade','retained_versions','unique_observation_keys','distinct_valid_observation_dates','acquisition_runs','verified_publication_timestamps','known_first_seen_versions','earliest_observation_date','latest_observation_date','earliest_first_seen_at_utc','latest_first_seen_at_utc','latest_retrieval_at_utc','retrieval_age_hours','retrieval_freshness','missing_identity','issue_time_research_eligible','reason'],
        'source_metadata_coverage.csv': ['runs_total','complete_runs','failed_runs','partial_runs','interrupted_runs','total_acquired_record_occurrences','unique_exact_series','incomplete_identity_series','retrieval_timestamps','source_publication_timestamps','source_publication_missing','source_revision_timestamps','source_revision_missing','earliest_first_seen_at_utc','latest_first_seen_at_utc','latest_retrieval_at_utc','status'],
    }
    complete=[r for r in runs if r['status']=='complete']
    coverage={'runs_total':len(runs),'complete_runs':len(complete),'failed_runs':sum(r['status']=='failed' for r in runs),'partial_runs':sum(r['status']=='partial' for r in runs),'interrupted_runs':sum(r['status']=='interrupted' for r in runs),'total_acquired_record_occurrences':len(versions),'unique_exact_series':sum(not r['missing_identity'] for r in series),'incomplete_identity_series':sum(r['missing_identity'] for r in series),'retrieval_timestamps':sum(bool(r['retrieval_at_utc']) for r in versions),'source_publication_timestamps':sum(bool(r['source_publication_at_utc']) for r in versions),'source_publication_missing':sum(not r['source_publication_at_utc'] for r in versions),'source_revision_timestamps':sum(bool(r['source_revision_at_utc']) for r in versions),'source_revision_missing':sum(not r['source_revision_at_utc'] for r in versions),'earliest_first_seen_at_utc':min((r['first_collection_at_utc'] for r in versions),default=None),'latest_first_seen_at_utc':max((r['first_collection_at_utc'] for r in versions),default=None),'latest_retrieval_at_utc':max((r['retrieval_at_utc'] for r in versions),default=None),'status':'no_live_acquisitions' if not runs else 'archive_inspected'}
    for name, rows in [('acquisition_runs.csv',runs),('record_version_summary.csv',versions),('series_acquisition_readiness.csv',series),('source_metadata_coverage.csv',[coverage])]:
        with (target/name).open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=schemas[name]);w.writeheader();w.writerows(rows)
    return target
