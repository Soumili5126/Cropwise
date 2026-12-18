"""Opt-in, append-only research capture. Does not write production datasets."""
from __future__ import annotations
import argparse
from datetime import date, datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path

from ml_engine.data_collection.api_client import DataGovAPIClient
from ml_engine.data_collection.config import APIConfig

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'research/west_bengal/stage_3_4/captures'
IDENTITY = ('State', 'District', 'Commodity', 'Market', 'Variety', 'Grade', 'Arrival_Date')


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def utc_text(value):
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError('Timezone-aware timestamp required')
    return value.astimezone(timezone.utc).isoformat()


def normalize_observation_date(value):
    for fmt in ('%d/%m/%Y', '%Y-%m-%d'):
        try: return datetime.strptime(value, fmt).date().isoformat()
        except (ValueError, TypeError): pass
    return None


def issue_time_available(record, issue_time, *, snapshot_verified=False):
    """Caller must independently verify the bundle; serialized flags are not proof."""
    issue = datetime.fromisoformat(utc_text(issue_time))
    if snapshot_verified is not True: return False
    try:
        first = datetime.fromisoformat(record['first_collection_at_utc'])
        if first.utcoffset() is None: return False
        return first <= issue
    except (KeyError, TypeError, ValueError): return False


def _read_prior(archive):
    """Trust only complete bundles whose manifest-bound page and record hashes match."""
    first = {}
    for manifest in sorted(archive.glob('*/manifest.json')):
        bundle = manifest.parent
        data = json.loads(manifest.read_text(encoding='utf-8'))
        if data.get('status') != 'complete' or data.get('schema_version') != 1: raise ValueError('Invalid prior capture manifest')
        records_path = bundle / 'observations.jsonl'
        raw = records_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != data['observations_sha256']: raise ValueError('Prior observation hash mismatch')
        verified_records = {}
        for page in data['pages']:
            page_path = bundle / page['file']
            if page_path.parent != bundle or hashlib.sha256(page_path.read_bytes()).hexdigest() != page['sha256']: raise ValueError('Prior page hash mismatch')
            payload = json.loads(page_path.read_bytes())
            for row in payload['records']:
                verified_records[(page['sha256'], digest({'source_id':data['source_id'], 'record':row}), page['retrieval_at_utc'])] = True
        for line in raw.splitlines():
            item = json.loads(line)
            if (item.get('snapshot_sha256'), item.get('source_record_sha256'), item.get('retrieval_at_utc')) not in verified_records: raise ValueError('Prior observation does not match retained page')
            when = datetime.fromisoformat(item['retrieval_at_utc'])
            if when.utcoffset() is None: raise ValueError('Prior retrieval timestamp must include a timezone')
            version = item['source_record_sha256']
            when_text = utc_text(when)
            if version not in first or datetime.fromisoformat(when_text) < datetime.fromisoformat(first[version]): first[version] = when_text
    return first


def capture(client, *, state, district, commodity, archive=ARCHIVE, clock=None, run_id=None, query_parameters=None):
    """Capture newly retrieved pages, version first-seen times, and immutable manifests.

    First-seen is scoped to this archive and exact source-record version, not to
    all Cropwise installations or earlier unindexed research acquisitions.
    """
    if not all(isinstance(v, str) and v.strip() for v in (state, district, commodity)): raise ValueError('Exact state, district and commodity required')
    clock = clock or (lambda: datetime.now(timezone.utc))
    archive = Path(archive)
    archive.mkdir(parents=True, exist_ok=True)
    with (archive / '.capture.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        first = _read_prior(archive)
        start = clock(); start_text = utc_text(start)
        run_id = run_id or start.astimezone(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        if not run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in run_id): raise ValueError('Invalid run ID')
        bundle = archive / run_id
        bundle.mkdir(exist_ok=False)
        pages, observations = [], []
        source_id = str(getattr(getattr(client, 'config', None), 'resource_id', '') or '')
        if not source_id: raise ValueError('Source resource identifier is required')
        for index, payload in enumerate(client.iter_pages(filters={'state':state, 'district':district, 'commodity':commodity})):
            retrieved = utc_text(clock())
            if datetime.fromisoformat(retrieved) < datetime.fromisoformat(start_text): raise ValueError('Clock moved backwards')
            rows = payload.get('records')
            if not isinstance(rows, list): raise ValueError('Missing source records')
            for row in rows:
                if not isinstance(row, dict): raise ValueError('Malformed source record')
                if any(str(row.get(k, '')).casefold() != v.casefold() for k, v in (('State',state), ('District',district), ('Commodity',commodity))): raise ValueError('Source record outside requested scope')
            page_bytes = canonical(payload)
            page_hash = hashlib.sha256(page_bytes).hexdigest()
            page_name = f'page_{index:06d}.json'
            (bundle / page_name).write_bytes(page_bytes)
            pages.append({'file':page_name, 'sha256':page_hash, 'retrieval_at_utc':retrieved, 'records':len(rows)})
            for row in rows:
                fingerprint = digest({'source_id':source_id, 'record':row})
                if fingerprint in first and datetime.fromisoformat(first[fingerprint]) > datetime.fromisoformat(retrieved): raise ValueError('Capture clock precedes prior observation')
                first.setdefault(fingerprint, retrieved)
                observations.append({'acquisition_run_id':run_id, 'page_id':page_name, 'state':row.get('State'), 'district':row.get('District'), 'commodity':row.get('Commodity'), 'market':row.get('Market'), 'variety':row.get('Variety'), 'grade':row.get('Grade'), 'source_observation_date':normalize_observation_date(row.get('Arrival_Date')), 'source_observation_date_raw':row.get('Arrival_Date'), 'source_publication_at_utc':None, 'source_revision_at_utc':None, 'first_collection_at_utc':first[fingerprint], 'first_collection_scope':'identical source record version in this archive', 'retrieval_at_utc':retrieved, 'source_id':source_id, 'snapshot_sha256':page_hash, 'source_record_sha256':fingerprint, 'snapshot_verified':True, 'publication_revision_status':'not_provided_or_not_verified'})
        record_bytes = b''.join(canonical(r)+b'\n' for r in observations)
        (bundle/'observations.jsonl').write_bytes(record_bytes)
        manifest = {'schema_version':1, 'status':'complete', 'source_id':source_id, 'requested_scope':{'state':state,'district':district,'commodity':commodity}, 'capture_started_at_utc':start_text, 'pages':pages, 'observations':len(observations), 'observations_sha256':hashlib.sha256(record_bytes).hexdigest(), 'first_collection_scope':'this archive only; exact record version', 'source_time_policy':'source publication and revision timestamps not inferred'}
        manifest['capture_completed_at_utc'] = utc_text(clock())
        manifest['query_parameters'] = query_parameters or dict(manifest['requested_scope'])
        # Exclusive creation leaves incomplete bundles without a completion marker on failure.
        with (bundle/'manifest.json').open('x', encoding='utf-8') as f: json.dump(manifest, f, indent=2, sort_keys=True)
        return bundle


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', default='West Bengal'); parser.add_argument('--district', required=True); parser.add_argument('--commodity', required=True)
    args=parser.parse_args()
    print(capture(DataGovAPIClient(APIConfig.from_env()), state=args.state, district=args.district, commodity=args.commodity))

if __name__ == '__main__': main()
