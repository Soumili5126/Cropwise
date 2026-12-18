"""Stage 3.10 read-only acquisition-date and observation progress reporting."""
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import csv

from ml_engine.research.collection_monitoring import FIELDS
from ml_engine.research.controlled_acquisition import ARCHIVE
from ml_engine.research.issue_time_capture import normalize_observation_date
from ml_engine.research.qualification_report import qualification


def utc_date(value):
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if dt.utcoffset() is None:
        raise ValueError('acquisition time must be timezone-aware')
    return dt.astimezone(timezone.utc).date().isoformat()


def report(archive=ARCHIVE):
    runs, versions, progress, checks, quality, readiness = qualification(archive)
    if any(c['status'] != 'pass' for c in checks):
        return runs, versions, [], checks, quality, readiness
    group=defaultdict(list)
    for v in versions: group[tuple(v[k] for k in FIELDS)].append(v)
    qmap={tuple(q[k] for k in FIELDS):q for q in quality}
    rmap={(tuple(r[k] for k in FIELDS),r['horizon_days']):r for r in readiness}
    result=[]
    for s in progress:
        key=tuple(s[k] for k in FIELDS); rows=group[key]; q=qmap[key]
        dates=sorted({date.fromisoformat(d) for v in rows if (d:=normalize_observation_date(v['observation_date_raw']))})
        missing=[]
        for left,right in zip(dates,dates[1:]):
            d=left+timedelta(days=1)
            while d<right:
                missing.append(d.isoformat());d+=timedelta(days=1)
        acquire_days=sorted({utc_date(v['retrieval_at_utc']) for v in rows})
        result.append({**s,'distinct_utc_acquisition_dates':len(acquire_days), 'utc_acquisition_dates':';'.join(acquire_days),
                       'observation_dates':';'.join(d.isoformat() for d in dates),
                       'one_day_exact_pairs':rmap[(key,1)]['valid_exact_target_pairs'],
                       'seven_day_exact_pairs':rmap[(key,7)]['valid_exact_target_pairs'],
                       'missing_calendar_dates_count':len(missing),'missing_calendar_dates':';'.join(missing),
                       'changed_price_candidates':q['changed_price_candidates'], 'changed_metadata_candidates':q['changed_metadata_candidates'],
                       'future_evaluation_eligible':False})
    return runs, versions, result, checks, quality, readiness


def write(output, archive=ARCHIVE):
    runs,versions,progress,checks,quality,readiness=report(archive)
    tables={'acquisition_history.csv':runs,'record_version_history.csv':versions,
            'series_observation_progress.csv':progress,'archive_integrity_report.csv':checks,
            'data_quality_report.csv':quality,'exact_target_pair_readiness.csv':readiness,
            'future_evaluation_readiness.csv':readiness}
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    for name,rows in tables.items():
        with (out/name).open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['status']);w.writeheader();w.writerows(rows)
    return tables

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--archive',type=Path,default=ARCHIVE)
    args=p.parse_args();write(args.output,args.archive)
