"""Read-only evidence screening; never enables forecasts or promotes research data."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import csv
import math
from pathlib import Path

from django.conf import settings
from .research_observations import PILOTS, ResearchArtifactError, load_research_dataset
from .source_inventory import local_snapshots, grade_audit, compare_cleaned_snapshots

DISTRICTS = ('Kolkata', 'Nadia', 'Hooghly', 'Purba Bardhaman', 'Bankura', 'Murshidabad', 'Jalpaiguri', 'Cooch Behar')
CROPS = ('potato', 'tomato', 'onion')

@dataclass(frozen=True)
class Thresholds:
    min_observations: int = 30
    max_age_days: int = 30
    max_gap_days: int = 30
    min_pairs: int = 10

def assess_series(rows, today, thresholds=Thresholds(), *, quality_known=True):
    """Screen exact grade-specific records; conflicts are excluded from usable pairs."""
    by_date = defaultdict(list)
    invalid = 0
    for row in rows:
        d = row.get('date')
        try:
            prices = tuple(float(row[k]) for k in ('min', 'modal', 'max'))
            valid = d is not None and d <= today and all(math.isfinite(v) and v > 0 for v in prices) and prices[0] <= prices[1] <= prices[2]
        except (ValueError, TypeError, KeyError):
            valid = False
        if not valid:
            invalid += 1
            continue
        by_date[d].append((prices, bool(row.get('conflict', False))))
    duplicates = sum(max(0, len(values) - len(set(values))) for values in by_date.values())
    conflicts = sum(1 for values in by_date.values() if any(v[1] for v in values) or len({v[0] for v in values}) > 1)
    dates = sorted(d for d, values in by_date.items() if not any(v[1] for v in values) and len({v[0] for v in values}) == 1)
    gaps = [(b-a).days for a,b in zip(dates, dates[1:])]
    date_set = set(dates)
    pairs = {str(h): sum(d + timedelta(days=h) in date_set for d in dates) for h in (1, 7)}
    latest = dates[-1] if dates else None
    age = (today-latest).days if latest else None
    reasons = []
    if not quality_known: reasons.append('Source duplicate, conflict, and grade evidence is incomplete.')
    if invalid or conflicts: reasons.append('Invalid observations or conflicting dates require review.')
    if len(dates) < thresholds.min_observations: reasons.append('Insufficient valid conflict-free observations.')
    if age is None or age > thresholds.max_age_days: reasons.append('Latest usable observation is stale or unavailable.')
    if not gaps or max(gaps) > thresholds.max_gap_days: reasons.append('Continuity threshold is not met or cannot be assessed.')
    if any(n < thresholds.min_pairs for n in pairs.values()): reasons.append('Insufficient exact-date target pairs for one or more horizons.')
    if invalid or conflicts: status = 'data_quality_issue'
    elif len(dates) < thresholds.min_observations: status = 'insufficient_history'
    elif age is None or age > thresholds.max_age_days: status = 'stale'
    elif reasons: status = 'qualification_pending'
    else: status = 'model_compatibility_pending'
    return {'observation_count': len(rows), 'valid_records': len(rows) - invalid, 'valid_conflict_free_dates': len(dates), 'earliest_date': dates[0].isoformat() if dates else None, 'latest_date': latest.isoformat() if latest else None, 'days_since_latest': age, 'freshness': 'unknown' if age is None else 'stale' if age > thresholds.max_age_days else 'fresh', 'largest_gap_days': max(gaps) if gaps else None, 'exact_duplicates_in_assessed_rows': duplicates, 'source_duplicate_count': None, 'conflicting_dates': conflicts if quality_known else None, 'invalid_records': invalid, 'target_pairs': pairs, 'historical_visualization_eligible': bool(dates), 'forecast_eligible': False, 'qualification_status': status, 'reasons': reasons + ['Model compatibility, evaluation and approval remain pending.']}


def build_catalogue(*, project_root=None, processed_dir=None, today=None, thresholds=None):
    root = Path(project_root or settings.PROJECT_ROOT)
    processed = Path(processed_dir or settings.ML_ENGINE_PROCESSED_DIR)
    today = today or date.today()
    thresholds = thresholds or Thresholds(**getattr(settings, 'DISTRICT_QUALIFICATION_THRESHOLDS', {}))
    results = []
    for district in DISTRICTS:
        for crop in CROPS:
            groups = defaultdict(list)
            qualified_series = None
            snapshots = local_snapshots(root, district, crop, include_sample_records=True)
            for snapshot in snapshots:
                sample = snapshot.pop('_records', None)
                if sample is not None:
                    sampled_groups = defaultdict(list)
                    for row in sample:
                        try: observed = datetime.strptime(row.get('Arrival_Date', ''), '%d/%m/%Y').date()
                        except (ValueError, TypeError): observed = None
                        grade = row.get('Grade') or None
                        sampled_groups[(row.get('Market'), row.get('Variety'), grade)].append({'date': observed, 'min': row.get('Min_Price'), 'modal': row.get('Modal_Price'), 'max': row.get('Max_Price')})
                    snapshot['coverage'] = 'bounded_sample'
                    snapshot['grade_audit'] = grade_audit(sample)
                    snapshot['series'] = []
                    for (market, variety, grade), rows in sorted(sampled_groups.items(), key=lambda item: tuple(str(x or '') for x in item[0])):
                        result = assess_series(rows, today, thresholds)
                        result.update({'market': market, 'variety': variety, 'grade': grade, 'forecast_eligible': False})
                        result['historical_visualization_eligible'] = False
                        result['reasons'].append('Bounded sample: historical visualization and forecasting qualification remain unapproved.')
                        if result['qualification_status'] == 'model_compatibility_pending': result['qualification_status'] = 'qualification_pending'
                        snapshot['series'].append(result)
            research_inventory = None
            source, state, note = None, 'qualification_pending', 'No approved dataset has been assessed; collection status is unknown.'
            if district == 'Kolkata':
                source = 'kolkata_cleaned'
                path = processed / f'mandi_prices_{crop}_cleaned.csv'
                if path.is_file():
                    try:
                        with path.open(encoding='utf-8-sig', newline='') as f:
                            reader = csv.DictReader(f)
                            required = {'Arrival_Date','Market','Variety','Commodity','Min_Price','Modal_Price','Max_Price'}
                            if not required.issubset(reader.fieldnames or []): raise ValueError('missing columns')
                            for row in reader:
                                if row['Commodity'].casefold() != crop: raise ValueError('commodity mismatch')
                                try: d = date.fromisoformat(row['Arrival_Date'])
                                except ValueError: d = None
                                groups[(row['Market'], row['Variety'], None)].append({'date':d, 'min':row['Min_Price'], 'modal':row['Modal_Price'], 'max':row['Max_Price']})
                        state, note = 'data_collected', 'Cleaned Kolkata data; original grade and conflict evidence are not available in these rows.'
                    except (OSError, UnicodeError, csv.Error, ValueError):
                        groups.clear(); state, note = 'qualification_pending', 'Cleaned data is unreadable or has an invalid schema or scope.'
                else: note = 'Approved cleaned dataset is missing; collection status is unassessed.'
            elif district in PILOTS and crop == 'onion':
                source = 'approved_research'
                try:
                    data = load_research_dataset(district, project_root=root)
                    qualified_series = data['qualified_series']
                    research_inventory = {'raw_record_count': len(data['source_records']), 'exact_deduplicated_record_count': len(data['observations']), 'exact_duplicate_records': len(data['source_records']) - len(data['observations']), 'conflicting_market_variety_date_keys': len(data['conflict_counts']), 'scope': 'validated research acquisition; not a cleaned production dataset'}
                    research_inventory['grade_audit'] = grade_audit([row['_source_row'] for row in data['source_records']])
                    for row in data['observations']:
                        groups[(row['_market'], row['_variety'], row['grade'])].append({'date':row['observation_date'], 'min':row['_min'], 'modal':row['_modal'], 'max':row['_max'], 'conflict':row['conflict_status'] == 'conflicted'})
                    state, note = 'data_collected', 'Approved research data only; not approved for forecasting.'
                except (ResearchArtifactError, OSError, UnicodeError, ValueError):
                    state, note = 'qualification_pending', 'Approved research evidence is unavailable or failed validation.'
            series = []
            for (market, variety, grade), rows in sorted(groups.items(), key=lambda x: tuple(str(v or '') for v in x[0])):
                result = assess_series(rows, today, thresholds, quality_known=source == 'approved_research')
                if qualified_series is not None:
                    result['historical_visualization_eligible'] = result['historical_visualization_eligible'] and (market, variety) in qualified_series
                    result['reasons'].append('Historical research qualification is at market-variety level; source conflicts are conservatively applied across grades. See the separate grade audit for source duplicates.')
                    if result['qualification_status'] == 'model_compatibility_pending':
                        result['qualification_status'] = 'qualification_pending'
                result.update({'market':market, 'variety':variety, 'grade':grade})
                series.append(result)
            available = any(x['status'] == 'assessed' and x['statistics']['record_count'] > 0 for x in snapshots)
            cleaned_count = sum(len(rows) for rows in groups.values()) if source == 'kolkata_cleaned' and state == 'data_collected' else None
            inventory_status = ('research_only_data_available' if research_inventory is not None else 'cleaned_data_available' if cleaned_count else 'raw_data_available' if available else 'no_local_source_snapshot' if not snapshots else 'local_snapshot_empty' if all(x['status'] == 'assessed' for x in snapshots) else 'not_assessed')
            reconciliation = compare_cleaned_snapshots(root, crop, path) if cleaned_count is not None else None
            results.append({'district':district, 'commodity':crop, 'source':source, 'status':state, 'reason':note, 'source_availability':inventory_status, 'snapshots':snapshots, 'research_inventory':research_inventory, 'cleaned_record_count':cleaned_count, 'raw_to_cleaned_reconciliation': reconciliation, 'series_count':len(series), 'series':series})
    return {'as_of_date':today.isoformat(), 'state':'West Bengal', 'thresholds':thresholds.__dict__, 'combinations':results}
