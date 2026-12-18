"""Read-only verification and conservative Stage 3.7 collection reports."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path

from ml_engine.research.controlled_acquisition import ARCHIVE, inspect_archive
from ml_engine.research.issue_time_capture import digest, _read_prior, normalize_observation_date

FIELDS = ('state', 'district', 'commodity', 'market', 'variety', 'grade')


def verify_archive(archive=ARCHIVE):
    """Verify each retained bundle without modifying or repairing any evidence."""
    results = []
    for bundle in sorted(Path(archive).glob('*')):
        if not bundle.is_dir():
            continue
        errors = []
        manifest_path = bundle / 'manifest.json'
        if not manifest_path.is_file():
            results.append({'run_id': bundle.name, 'status': 'fail', 'issues': 'incomplete or interrupted bundle'})
            continue
        try:
            m = json.loads(manifest_path.read_text())
            if m.get('status') != 'complete' or m.get('schema_version') != 1 or not m.get('source_id'):
                errors.append('invalid completion metadata')
            raw = (bundle / 'observations.jsonl').read_bytes()
            if hashlib.sha256(raw).hexdigest() != m['observations_sha256']:
                errors.append('observation hash mismatch')
            expected = Counter()
            for p in m['pages']:
                if Path(p['file']).name != p['file']:
                    raise ValueError('invalid page path')
                data = (bundle / p['file']).read_bytes()
                if hashlib.sha256(data).hexdigest() != p['sha256']:
                    errors.append('page hash mismatch: ' + p['file'])
                payload = json.loads(data)
                if len(payload['records']) != p['records']:
                    errors.append('page count mismatch: ' + p['file'])
                for row in payload['records']:
                    fingerprint = digest({'source_id': m['source_id'], 'record': row})
                    identity = tuple(row.get(k) for k in ('State','District','Commodity','Market','Variety','Grade'))
                    expected[(p['file'], p['sha256'], p['retrieval_at_utc'], fingerprint, identity, row.get('Arrival_Date'), normalize_observation_date(row.get('Arrival_Date')))] += 1
            items = [json.loads(line) for line in raw.splitlines()]
            if len(items) != m['observations']:
                errors.append('observation count mismatch')
            actual = Counter()
            for item in items:
                if item.get('acquisition_run_id') != bundle.name or item.get('source_id') != m['source_id']:
                    errors.append('run or source reference mismatch')
                if not item.get('first_collection_at_utc') or not item.get('retrieval_at_utc'):
                    errors.append('missing collection timestamp')
                actual[(item.get('page_id'), item.get('snapshot_sha256'), item.get('retrieval_at_utc'), item.get('source_record_sha256'), tuple(item.get(k) for k in FIELDS), item.get('source_observation_date_raw'), item.get('source_observation_date'))] += 1
            if expected != actual:
                errors.append('record fingerprint, identity, page reference or occurrence mismatch')
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            errors.append('unreadable or malformed evidence: ' + type(exc).__name__)
        results.append({'run_id':bundle.name,'status':'fail' if errors else 'pass','issues':'; '.join(sorted(set(errors)))})
    if results and all(r['status'] == 'pass' for r in results):
        try:
            first = _read_prior(Path(archive))
            for result in results:
                for line in (Path(archive)/result['run_id']/'observations.jsonl').read_text().splitlines():
                    item = json.loads(line)
                    if item['first_collection_at_utc'] != first[item['source_record_sha256']]:
                        result['status'] = 'fail'
                        result['issues'] = 'first-seen timestamp mismatch'
                        break
        except (OSError, ValueError, KeyError, TypeError):
            results.append({'run_id':'archive', 'status':'fail', 'issues':'cross-run first-seen verification failed'})
    return results


def collection_report(archive=ARCHIVE):
    checks = verify_archive(archive)
    if any(r['status'] != 'pass' for r in checks):
        return [{'run_id':r['run_id'], 'status':'unverified', 'reason':r['issues']} for r in checks], [], [], checks, []
    runs, versions, series = inspect_archive(archive)
    for run in runs:
        manifest_path = Path(archive)/run['run_id']/'manifest.json'
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            run.update({'started_at_utc':manifest.get('capture_started_at_utc'), 'completed_at_utc':manifest.get('capture_completed_at_utc'), 'source_id':manifest.get('source_id'), 'page_count':len(manifest.get('pages', [])), 'records_archived':manifest.get('observations'), 'query_parameters':json.dumps(manifest.get('query_parameters', manifest.get('requested_scope', {})), sort_keys=True)})
    grouped = defaultdict(list)
    for v in versions:
        grouped[tuple(v[k] for k in FIELDS)].append(v)
    statuses, readiness = [], []
    for s in series:
        rows = grouped[tuple(s[k] for k in FIELDS)]
        counts = Counter(r['classification'] for r in rows)
        status = {**s, 'archived_occurrences':len(rows), 'new':counts['new'], 'identical':counts['identical'], 'changed_price_candidate':counts['revised_values'], 'changed_metadata_candidate':counts['source_metadata_changed'], 'identity_incomplete_count':counts['identity_incomplete'], 'hash_verification':'pass'}
        statuses.append(status)
        readiness.append({**{k:s[k] for k in FIELDS}, 'acquisition_coverage':'bounded captures only', 'archive_integrity':'pass', 'observation_history':'insufficient' if s['distinct_valid_observation_dates'] < 30 else 'requires quality and pair assessment', 'issue_time_metadata':'publication and revision timestamps unverified', 'source_provenance':'retained pages and collection timestamps verified', 'future_research_eligibility':'not qualified', 'reason':'Insufficient verified historical issue-time availability; history, exact-date pairs, quality and future holdout require independent assessment.'})
    return runs, versions, statuses, checks, readiness


def write_reports(output, archive=ARCHIVE):
    target = Path(output)
    target.mkdir(parents=True, exist_ok=True)
    datasets = collection_report(archive)
    names = ('acquisition_history.csv','record_version_summary.csv','series_collection_status.csv','archive_integrity_report.csv','issue_time_readiness.csv')
    for name, rows in zip(names, datasets):
        path = target / name
        if path.exists():
            raise FileExistsError(path)
        fields = list(rows[0]) if rows else ['status']
        with path.open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return datasets


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    args = parser.parse_args()
    write_reports(args.output, args.archive)
