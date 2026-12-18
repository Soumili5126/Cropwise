"""Bounded local snapshot inventory. Data here does not authorize forecasts."""
from collections import Counter, defaultdict
from datetime import date, datetime
import hashlib
import json
import math
from pathlib import Path

FIELDS = ('State', 'District', 'Commodity', 'Market', 'Variety', 'Grade', 'Arrival_Date', 'Min_Price', 'Modal_Price', 'Max_Price')


def summarize_records(rows):
    """Count records within one snapshot only; preserve exact grade and market labels."""
    canonical = Counter()
    keys = defaultdict(set)
    missing = invalid = 0
    dates = []
    series = set()
    for row in rows:
        if not isinstance(row, dict):
            missing += 1
            continue
        canonical[json.dumps(row, sort_keys=True, ensure_ascii=False)] += 1
        missing += int(any(row.get(k) is None or str(row.get(k)).strip() == '' for k in FIELDS))
        try:
            prices = tuple(float(row[k]) for k in ('Min_Price', 'Modal_Price', 'Max_Price'))
            if not all(math.isfinite(v) and v > 0 for v in prices) or not prices[0] <= prices[1] <= prices[2]: invalid += 1
        except (KeyError, ValueError, TypeError):
            invalid += 1
        raw_date = str(row.get('Arrival_Date') or '')
        parsed = None
        for fmt in ('%Y-%m-%d', '%d/%m/%Y'):
            try:
                parsed = datetime.strptime(raw_date, fmt).date()
                break
            except ValueError:
                pass
        if parsed: dates.append(parsed)
        identity = tuple(row.get(k) for k in ('Market', 'Variety', 'Grade'))
        if all(v is not None and str(v).strip() for v in identity):
            series.add(identity)
            if parsed: keys[(parsed, *identity)].add(json.dumps(row, sort_keys=True, ensure_ascii=False))
    return {'record_count': len(rows), 'exact_duplicate_records': sum(n-1 for n in canonical.values()), 'conflicting_duplicate_keys': sum(len(v)>1 for v in keys.values()), 'invalid_price_records': invalid, 'missing_required_field_records': missing, 'earliest_date': min(dates).isoformat() if dates else None, 'latest_date': max(dates).isoformat() if dates else None, 'exact_series_count': len(series)}


def _load(path):
    if path.stat().st_size > 10_000_000: raise ValueError('Snapshot exceeds size limit')
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def local_snapshots(root, district, crop, *, include_sample_records=False):
    """Only enumerate controlled snapshot directories and fixed crop filenames."""
    found = []
    candidates = []
    if district == 'Kolkata':
        candidates.extend((p, 'collector_snapshot') for p in sorted((root / 'datasets/raw').glob(f'mandi_prices_{crop}_*.json')))
    sample_name = f"{crop}_{district.lower().replace(' ', '_')}.json"
    sample = root / 'research/west_bengal/source_snapshots/mandi' / sample_name
    if sample.is_file(): candidates.append((sample, 'research_sample'))
    for path, kind in candidates:
        try:
            path.resolve().relative_to(root.resolve())
            payload, digest = _load(path)
            if kind == 'research_sample':
                filters = payload['filters']
                if filters.get('district') != district or str(filters.get('commodity','')).casefold() != crop or filters.get('state') != 'West Bengal': raise ValueError('scope mismatch')
                rows = payload['latest_sample_records']
                if not isinstance(rows, list) or len(rows) != payload['latest_sample_returned']: raise ValueError('sample count mismatch')
                total = payload.get('source_total_rows_for_filter')
            else:
                pages = payload['pages']
                if not isinstance(pages, list): raise ValueError('pages invalid')
                rows = []
                for page in pages:
                    if not isinstance(page, dict) or not isinstance(page.get('records'), list): raise ValueError('records invalid')
                    rows.extend(page['records'])
                total = None
            if any(not isinstance(r, dict) or r.get('District') != district or str(r.get('Commodity','')).casefold() != crop or r.get('State') != 'West Bengal' for r in rows): raise ValueError('record scope mismatch')
            result = {'snapshot_id':path.name, 'kind':kind, 'status':'assessed', 'sha256':digest, 'source_reported_total':total, 'statistics':summarize_records(rows)}
            if include_sample_records and kind == 'research_sample': result['_records'] = rows
            found.append(result)
        except (OSError, UnicodeError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            found.append({'snapshot_id':path.name, 'kind':kind, 'status':'unverified', 'statistics':None})
    return found


def grade_audit(rows):
    """Attribute exact duplicates and source variants without merging grades."""
    exact = Counter(json.dumps(row, sort_keys=True, ensure_ascii=False) for row in rows)
    per_grade = defaultdict(lambda: {'records': 0, 'exact_duplicate_records': 0, 'conflicting_keys': []})
    coarse = defaultdict(set)
    keyed = defaultdict(set)
    unknown = 0
    for row in rows:
        grade = row.get('Grade')
        grade = grade if grade is not None and str(grade).strip() else None
        key = (row.get('Market'), row.get('Variety'), grade)
        per_grade[key]['records'] += 1
        if grade is None: unknown += 1
        serialized = json.dumps(row, sort_keys=True, ensure_ascii=False)
        date_value = row.get('Arrival_Date')
        if date_value and key[0] and key[1]:
            keyed[(date_value, *key)].add(serialized)
            coarse[(date_value, key[0], key[1])].add(grade)
    for raw, count in exact.items():
        row = json.loads(raw)
        grade = row.get('Grade')
        grade = grade if grade is not None and str(grade).strip() else None
        per_grade[(row.get('Market'), row.get('Variety'), grade)]['exact_duplicate_records'] += count - 1
    for (day, market, variety, grade), variants in keyed.items():
        if len(variants) > 1:
            per_grade[(market, variety, grade)]['conflicting_keys'].append({'date': day, 'variant_count': len(variants)})
    cross_grade = [{'date': day, 'market': market, 'variety': variety, 'grades': sorted(grades, key=lambda g: str(g or '')), 'grade_count': len(grades)} for (day, market, variety), grades in coarse.items() if len(grades) > 1]
    return {'grade_known_records': len(rows) - unknown, 'grade_unknown_records': unknown,
            'cross_grade_keys': len(cross_grade), 'cross_grade_ambiguities': cross_grade,
            'groups': [{'market': m, 'variety': v, 'grade': g, **value} for (m, v, g), value in sorted(per_grade.items(), key=lambda x: tuple(str(y or '') for y in x[0]))]}


def compare_cleaned_snapshots(root, crop, cleaned_path):
    """Compare independently cleaned snapshots; a match is not provenance."""
    import pandas as pd
    from ml_engine.data_collection.fetch_mandi_data import deduplicate_records
    from ml_engine.preprocessing.preprocess_mandi_data import preprocess_frame
    columns = ['Arrival_Date', 'Market', 'Commodity', 'Variety', 'Min_Price', 'Modal_Price', 'Max_Price', 'Source_Record_Count']
    try:
        cleaned = pd.read_csv(cleaned_path)
        if not set(columns).issubset(cleaned.columns): raise ValueError('invalid cleaned schema')
        def signatures(frame):
            result = []
            for _, row in frame.iterrows():
                date_value = pd.to_datetime(row['Arrival_Date'], errors='coerce')
                if pd.isna(date_value): continue
                result.append((date_value.date().isoformat(), str(row['Market']), str(row['Commodity']).casefold(), str(row['Variety']), *(round(float(row[c]), 6) for c in columns[4:])))
            return result
        clean = signatures(cleaned)
        matches = set()
        snapshots = []
        for path in sorted((root / 'datasets/raw').glob(f'mandi_prices_{crop}_*.json')):
            try:
                path.resolve().relative_to(root.resolve())
                payload, _ = _load(path)
                rows = [r for page in payload['pages'] for r in page['records']]
                if any(r.get('District') != 'Kolkata' or r.get('State') != 'West Bengal' or str(r.get('Commodity','')).casefold() != crop for r in rows): raise ValueError('scope')
                unique = deduplicate_records(rows)
                processed, _ = preprocess_frame(pd.DataFrame(unique), expected_commodity=crop)
                candidates = set(signatures(processed))
                overlap = set(clean) & candidates
                matches.update(overlap)
                snapshots.append({'snapshot_id': path.name, 'raw_records': len(rows), 'exact_duplicates_removed': len(rows)-len(unique), 'records_retained_by_cleaning': int(processed['Source_Record_Count'].sum()), 'records_excluded_by_cleaning': len(unique)-int(processed['Source_Record_Count'].sum()), 'independently_cleaned_rows': len(processed), 'matching_cleaned_rows': len(overlap), 'status': 'compared'})
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                snapshots.append({'snapshot_id': path.name, 'status': 'unverified'})
        return {'status': 'partial', 'cleaned_rows': len(cleaned), 'matched_rows_in_any_snapshot': len(matches), 'unmatched_rows': len(cleaned)-len(matches), 'snapshots': snapshots, 'reason': 'Values compared to six decimal places; matches do not establish which snapshot contributed. Retained history and grade provenance remain unverified.'}
    except (OSError, ValueError, KeyError, TypeError):
        return {'status': 'unassessed', 'reason': 'Cleaned dataset cannot be compared reliably.'}
