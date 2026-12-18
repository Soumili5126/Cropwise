from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from django.test import SimpleTestCase
from rest_framework.test import APIClient
from .district_availability import Thresholds, assess_series, build_catalogue
from .source_inventory import summarize_records, grade_audit, compare_cleaned_snapshots


class QualificationTests(SimpleTestCase):
    today = date(2026, 12, 15)

    def rows(self, count=40, end=None):
        end = end or self.today
        return [{'date': end - timedelta(days=i), 'min': 90, 'modal': 100, 'max': 110} for i in range(count)]

    def test_sufficient_series_still_requires_model_approval(self):
        result = assess_series(self.rows(), self.today)
        self.assertEqual(result['qualification_status'], 'model_compatibility_pending')
        self.assertFalse(result['forecast_eligible'])
        self.assertGreater(result['target_pairs']['7'], 0)

    def test_stale_and_insufficient(self):
        self.assertEqual(assess_series(self.rows(end=self.today-timedelta(days=40)), self.today)['qualification_status'], 'stale')
        self.assertEqual(assess_series(self.rows(2), self.today)['qualification_status'], 'insufficient_history')

    def test_conflict_and_invalid_prices(self):
        rows = self.rows()
        rows.append(dict(rows[0], modal=105))
        rows.append(dict(rows[1], modal=200))
        result = assess_series(rows, self.today)
        self.assertEqual(result['qualification_status'], 'data_quality_issue')
        self.assertEqual(result['conflicting_dates'], 1)
        self.assertEqual(result['invalid_records'], 1)

    def test_missing_and_empty_datasets_are_distinct(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'mandi_prices_onion_cleaned.csv').write_text('Arrival_Date,Market,Variety,Commodity,Min_Price,Modal_Price,Max_Price\n')
            catalogue = build_catalogue(project_root=root, processed_dir=root, today=self.today)
            entries = {(x['district'], x['commodity']): x for x in catalogue['combinations']}
            self.assertEqual(len(entries), 24)
            self.assertEqual(entries['Kolkata', 'onion']['status'], 'data_collected')
            self.assertEqual(entries['Kolkata', 'onion']['series_count'], 0)
            self.assertEqual(entries['Kolkata', 'onion']['cleaned_record_count'], 0)
            self.assertEqual(entries['Kolkata', 'potato']['status'], 'qualification_pending')
            self.assertEqual(entries['Kolkata', 'potato']['source_availability'], 'no_local_source_snapshot')

    def test_api_uses_standard_envelope(self):
        response = APIClient().get('/api/district-availability/')
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.data['success'])
        self.assertEqual(len(response.data['data']['combinations']), 24)
        self.assertNotIn('historical_observations.csv', str(response.data))

    def test_snapshot_counts_preserve_grade_and_exact_duplicates(self):
        row = dict(State='West Bengal', District='Nadia', Commodity='Onion', Market='Karimpur', Variety='Nasik', Grade='FAQ', Arrival_Date='01/12/2026', Min_Price='90', Modal_Price='100', Max_Price='110')
        grade = dict(row, Grade='Other')
        conflict = dict(row, Modal_Price='105')
        invalid = dict(row, Arrival_Date='02/12/2026', Modal_Price='200')
        summary = summarize_records([row, row.copy(), grade, conflict, invalid])
        self.assertEqual(summary['record_count'], 5)
        self.assertEqual(summary['exact_duplicate_records'], 1)
        self.assertEqual(summary['conflicting_duplicate_keys'], 1)
        self.assertEqual(summary['invalid_price_records'], 1)
        self.assertEqual(summary['exact_series_count'], 2)

    def test_exact_calendar_pairs_and_api_is_read_only(self):
        rows = self.rows(8)
        self.assertEqual(assess_series(rows, self.today)['target_pairs'], {'1': 7, '7': 1})
        self.assertEqual(APIClient().post('/api/district-availability/').status_code, 405)

    def test_grade_audit_separates_cross_grade_and_within_grade_variants(self):
        row = dict(Market='M', Variety='V', Grade='FAQ', Arrival_Date='01/12/2026', Modal_Price='100')
        audit = grade_audit([row, row.copy(), dict(row, Modal_Price='110'), dict(row, Grade='Other'), dict(row, Grade=None)])
        groups = {x['grade']: x for x in audit['groups']}
        self.assertEqual(groups['FAQ']['exact_duplicate_records'], 1)
        self.assertEqual(groups['FAQ']['conflicting_keys'][0]['variant_count'], 2)
        self.assertEqual(len(groups['Other']['conflicting_keys']), 0)
        self.assertEqual(audit['cross_grade_keys'], 1)
        self.assertEqual(audit['grade_unknown_records'], 1)

    def test_reconciliation_reports_unmatched_without_claiming_lineage(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            clean = root / 'clean.csv'
            clean.write_text('Arrival_Date,Market,Commodity,Variety,Min_Price,Modal_Price,Max_Price,Source_Record_Count\n2026-12-01,M,onion,V,90,100,110,1\n')
            result = compare_cleaned_snapshots(root, 'onion', clean)
            self.assertEqual(result['unmatched_rows'], 1)
            self.assertEqual(result['status'], 'partial')

    def test_samples_are_bounded_and_kolkata_grade_unknown(self):
        response = APIClient().get('/api/district-availability/')
        entries = {(x['district'], x['commodity']): x for x in response.data['data']['combinations']}
        self.assertTrue(all(row['grade'] is None for row in entries['Kolkata', 'potato']['series']))
        sample = entries['Nadia', 'tomato']['snapshots'][0]
        self.assertEqual(sample['coverage'], 'bounded_sample')
        self.assertTrue(all(not x['forecast_eligible'] for x in sample['series']))
