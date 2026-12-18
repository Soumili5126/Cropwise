"""Read-only Stage 3.8 exact-series, quality, and horizon readiness reports."""
from collections import Counter, defaultdict
from datetime import date, timedelta
import csv
import json
from pathlib import Path

from ml_engine.research.collection_monitoring import FIELDS, collection_report
from ml_engine.research.controlled_acquisition import ARCHIVE
from ml_engine.research.issue_time_capture import digest, normalize_observation_date


def price(value):
    try:
        from decimal import Decimal
        n = Decimal(str(value))
        return n if n.is_finite() and n > 0 else None
    except Exception:
        return None


def build(archive=ARCHIVE):
    archive = Path(archive)
    runs, versions, series, checks, _ = collection_report(archive)
    if any(c['status'] != 'pass' for c in checks):
        return runs, versions, [], checks, [], []
    rows = {}
    for run in runs:
        directory = archive/run['run_id']
        manifest = json.loads((directory/'manifest.json').read_text())
        for page in manifest['pages']:
            for row in json.loads((directory/page['file']).read_text())['records']:
                rows[digest({'source_id':manifest['source_id'], 'record':row})] = row
    grouped = defaultdict(list)
    for version in versions:
        grouped[tuple(version[k] for k in FIELDS)].append(version)
    progress, quality, readiness = [], [], []
    for summary in series:
        identity = {k:summary[k] for k in FIELDS}
        occurrences = grouped[tuple(identity[k] for k in FIELDS)]
        unique = {v['source_record_sha256']:rows[v['source_record_sha256']] for v in occurrences}
        by_date = defaultdict(list)
        missing = invalid = bad_rel = invalid_date = missing_id = 0
        for row in unique.values():
            vals = [row.get(k) for k in ('Min_Price','Modal_Price','Max_Price')]
            missing += sum(v is None or str(v).strip()=='' for v in vals)
            prices = [price(v) for v in vals]
            invalid += sum(v is not None and str(v).strip()!='' and price(v) is None for v in vals)
            bad_rel += int(all(v is not None for v in prices) and not prices[0] <= prices[1] <= prices[2])
            missing_id += int(any(row.get(k) is None or not str(row.get(k)).strip() for k in ('State','District','Commodity','Market','Variety','Grade')))
            d = normalize_observation_date(row.get('Arrival_Date'))
            if not d: invalid_date += 1
            elif prices[1] is not None and all(v is not None for v in prices) and prices[0] <= prices[1] <= prices[2]: by_date[d].append(prices[1])
        # Conflicting exact-date modal values cannot form unambiguous target pairs.
        usable = {date.fromisoformat(d):vals[0] for d,vals in by_date.items() if len(set(vals)) == 1}
        dates = sorted(usable)
        gaps = [int((b-a).days)-1 for a,b in zip(dates,dates[1:])]
        large = sum(abs(usable[b]-usable[a])/usable[a] > .5 for a,b in zip(dates,dates[1:]))
        conflicts = sum(len(set(vals)) > 1 for vals in by_date.values())
        q = {**identity,'unique_versions':len(unique),'archived_occurrences':len(occurrences),'repeated_identical_occurrences':sum(v['classification']=='identical' for v in occurrences),'missing_price_fields':missing,'invalid_nonpositive_price_fields':invalid,'invalid_price_relationship_versions':bad_rel,'invalid_date_versions':invalid_date,'missing_identity_versions':missing_id,'conflicting_modal_dates':conflicts,'missing_calendar_days_between_valid_dates':sum(gaps),'largest_gap_days':max(gaps,default=0),'consecutive_changes_over_50_percent':large,'units_status':'unverified: source records do not specify units','integrity':'pass'}
        quality.append(q)
        progress.append(summary)
        for h in (1,7):
            targets = {d+timedelta(days=h) for d in dates if d+timedelta(days=h) in usable}
            readiness.append({**identity,'horizon_days':h,'distinct_observation_dates':summary['distinct_valid_observation_dates'],'valid_exact_target_pairs':len(targets),'distinct_target_dates':len(targets),'acquisition_runs':summary['acquisition_runs'],'retrieval_timestamps':sum(bool(v['retrieval_at_utc']) for v in occurrences),'first_seen_timestamps':sum(bool(v['first_collection_at_utc']) for v in occurrences),'verified_source_publication_timestamps':0,'verified_source_revision_timestamps':0,'archive_integrity':'pass','missing_identity':summary['missing_identity'],'data_quality_issues':missing+invalid+bad_rel+invalid_date+missing_id+conflicts,'units':'unverified','minimum_history_screen':'pass' if len(dates)>=30 else 'insufficient','minimum_pairs_screen':'pass' if len(targets)>=20 else 'insufficient','strict_issue_time_eligible':False,'future_evaluation_eligible':False,'reason':'Requires prospective issue-time evidence, sufficient distinct dates and exact pairs, quality review, verified units and new chronological holdout.'})
    return runs, versions, progress, checks, quality, readiness


def write(output, archive=ARCHIVE):
    target = Path(output); target.mkdir(parents=True, exist_ok=True)
    tables = build(archive)
    for name, data in zip(('acquisition_history.csv','record_version_history.csv','series_observation_progress.csv','archive_integrity_report.csv','data_quality_report.csv','forecasting_readiness.csv'), tables):
        path = target/name
        with path.open('x', encoding='utf-8', newline='') as f:
            writer=csv.DictWriter(f, fieldnames=list(data[0]) if data else ['status'])
            writer.writeheader();writer.writerows(data)
    return tables


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output', type=Path);p.add_argument('--archive',type=Path,default=ARCHIVE)
    args=p.parse_args();write(args.output,args.archive)
