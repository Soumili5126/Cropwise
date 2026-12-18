from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from ml_engine.research.district_evaluation import exact_pairs, split_windows, score_windows, metrics, sha256, PARAMETERS


def observations(count=180):
    return [{'date':pd.Timestamp('2020-01-01')+pd.Timedelta(days=i), 'price':100+i, 'district':'Nadia', 'commodity':'onion', 'market':'M', 'variety':'V', 'grade':'FAQ'} for i in range(count)]


def test_exact_dates_and_identity():
    rows = observations(20)
    assert len(exact_pairs(rows, 1)) == 12
    assert len(exact_pairs(rows, 7)) == 6
    rows[10]['grade'] = 'Other'
    with pytest.raises(ValueError): exact_pairs(rows, 1)


def test_irregular_dates_do_not_fill_missing_targets():
    rows = observations(20)
    rows.pop(10)
    pairs = exact_pairs(rows, 1)
    assert all(p['origin'] != pd.Timestamp('2020-01-10') for p in pairs)
    assert all(p['origin'] != pd.Timestamp('2020-01-18') for p in pairs)


def test_split_train_labels_precede_window_and_holdout():
    pairs = exact_pairs(observations(), 7)
    windows = split_windows(pairs, 7)
    assert len(windows) == 4
    for _, _, train, evaluation in windows:
        assert max(x['target'] for x in train) < min(x['origin'] for x in evaluation)
    assert windows[2][3][-1]['origin'] < windows[3][3][0]['origin']


def test_sparse_split_is_rejected_and_zero_mape():
    assert split_windows(exact_pairs(observations(35), 1), 1) == []
    m = metrics([0, 10], [1, 8])
    assert m['mape_percent'] == pytest.approx(20)
    assert m['mape_excluded_zero'] == 1
    assert metrics([0], [1])['mape_percent'] is None


def test_reproducibility_and_training_boundary():
    windows = split_windows(exact_pairs(observations(), 1), 1)
    identity = {'district':'Nadia', 'commodity':'onion', 'market':'M', 'variety':'V', 'grade':'FAQ'}
    a = score_windows(identity, 1, windows)
    b = score_windows(identity, 1, windows)
    assert a == b
    assert all(row['training_target_end'] < row['origin_date'] for row in a)


def test_hash_records_content(tmp_path):
    p = tmp_path / 'source'; p.write_text('one')
    old = sha256(p); p.write_text('two')
    assert old != sha256(p)
