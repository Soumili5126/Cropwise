"""Build conservative Stage 3.9 qualification reports from verified capture bundles."""
from pathlib import Path
import csv
from collections import Counter, defaultdict
from ml_engine.research.prospective_readiness import build
from ml_engine.research.controlled_acquisition import ARCHIVE
from ml_engine.research.collection_monitoring import FIELDS


def qualification(archive=ARCHIVE):
    runs, versions, progress, checks, quality, readiness = build(archive)
    # AGMARKNET's standard is informative, but resource-level unit semantics
    # and compatibility with every archived record are not yet documented.
    for row in readiness:
        row.update(unit_verification='unverified for this API resource',
                   source_publication='unknown', source_revision='unknown',
                   historical_availability='not established', future_holdout='not defined or reserved')
    classifications = defaultdict(Counter)
    for version in versions:
        classifications[tuple(version[k] for k in FIELDS)][version['classification']] += 1
    for row in quality:
        row['unit_consistency']='not verifiable from retained record fields'
        counts = classifications[tuple(row[k] for k in FIELDS)]
        row['changed_price_candidates'] = counts['revised_values']
        row['changed_metadata_candidates'] = counts['source_metadata_changed']
    return runs, versions, progress, checks, quality, readiness


def write(output, archive=ARCHIVE):
    runs, versions, progress, checks, quality, readiness = qualification(archive)
    root=Path(output); root.mkdir(parents=True,exist_ok=True)
    tables={'acquisition_history.csv':runs,'record_version_history.csv':versions,
            'series_observation_progress.csv':progress,'archive_integrity_report.csv':checks,
            'data_quality_report.csv':quality,'exact_target_pair_readiness.csv':readiness,
            'future_evaluation_readiness.csv':readiness}
    for name,rows in tables.items():
        with (root/name).open('x',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['status'])
            writer.writeheader();writer.writerows(rows)
    return tables


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--archive',type=Path,default=ARCHIVE)
    a=p.parse_args();write(a.output,a.archive)
