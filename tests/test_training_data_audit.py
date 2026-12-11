"""Tests for the read-only training dataset quality audit."""

import hashlib

import pandas as pd
import pytest

from ml_engine.dataset_preparation.validate_training_data import (
    AuditError,
    audit_dataframe,
    chronological_split,
    run_audit,
)


def training_frame(horizon=1):
    target = "target_price_1_day" if horizon == 1 else "target_price_7_days"
    rows = []
    for day, date in enumerate(pd.date_range("2025-01-01", periods=100), start=1):
        rows.append({
            "Arrival_Date": date.strftime("%Y-%m-%d"), "Commodity": "Potato",
            "Market": "Market A" if day % 2 else "Market B",
            "Variety": "Jyoti" if day % 3 else "Other",
            "Min_Price": 8, "Modal_Price": 10 + day, "Max_Price": 12 + day,
            "Source_Record_Count": 1, "previous_observation_price": day,
            target: 20 + day,
        })
    return pd.DataFrame(rows)


def test_audit_checks_quality_group_counts_and_target_stats():
    frame = training_frame()
    frame["target_price_1_day"] = frame["target_price_1_day"].astype(object)
    frame.loc[0, "target_price_1_day"] = -5
    frame.loc[1, "target_price_1_day"] = "bad"
    frame = pd.concat([frame, frame.iloc[[2]]], ignore_index=True)
    findings, report = audit_dataframe(frame, "potato", 1)
    assert findings["duplicate_keys"] == 1
    assert findings["target_quality"]["nonnumeric"] == 1
    assert findings["target_quality"]["nonpositive"] == 1
    assert findings["target_quality"]["stats"]["minimum"] == -5
    assert "Row counts by market" in report
    assert "Target statistics" in report


def test_leakage_check_reports_target_like_input_columns():
    frame = training_frame()
    frame["future_price_hint"] = 99
    findings, report = audit_dataframe(frame, "potato", 1)
    assert findings["suspicious_input_columns"] == ["future_price_hint"]
    assert "POTENTIAL LEAKAGE" in report


def test_chronological_splits_keep_dates_ordered_and_embargo_target_horizon():
    frame = training_frame(horizon=7)
    splits = chronological_split(frame, 7)
    assert splits["chronological"] is True
    assert splits["train"]["end"] < splits["validation"]["start"]
    assert splits["validation"]["end"] < splits["test"]["start"]
    assert splits["train"]["end"] + pd.Timedelta(7, unit="D") < splits["validation_boundary"]
    assert splits["validation"]["end"] + pd.Timedelta(7, unit="D") < splits["test_boundary"]
    assert splits["train_purged_for_horizon"] > 0


def test_missing_required_columns_raise_audit_error():
    with pytest.raises(AuditError, match="Missing required columns"):
        audit_dataframe(pd.DataFrame({"Arrival_Date": []}), "potato", 1)


def test_run_audit_writes_report_without_modifying_csvs(tmp_path):
    target_dir = tmp_path / "training"
    target_dir.mkdir()
    for crop in ("potato", "tomato", "onion"):
        for horizon in (1, 7):
            frame = training_frame(horizon)
            source = target_dir / f"{crop}_{horizon}_day_training.csv"
            frame.to_csv(source, index=False)
    inputs = sorted(target_dir.glob("*_training.csv"))
    before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
    report_path = target_dir / "audit_report.txt"
    report = run_audit(target_dir, report_path)
    after = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
    assert before == after
    assert "Datasets successfully audited: 6/6" in report
    assert report_path.read_text(encoding="utf-8") == report


def test_audit_skips_missing_files_with_warning(tmp_path):
    with pytest.warns(RuntimeWarning, match="Missing training dataset"):
        report = run_audit(tmp_path)
    assert "Datasets successfully audited: 0/6" in report
