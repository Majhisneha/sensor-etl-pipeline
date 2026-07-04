"""
test_validate.py
-----------------
Unit tests for the data-quality gate. Focused on validate.py since the
review that preceded this project pointed at validation/modeling as the
highest-leverage layer to get right.

Note: fixture rows below use fabricated values on purpose (that's what
unit test fixtures are for) — this does not affect the pipeline's actual
data source, which is the real CCPP dataset read via src/extract.py.
"""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import validate  # noqa: E402


def _base_row(**overrides):
    row = {
        "reading_id": "R1",
        "equipment_id": "CCGT_UNIT01",
        "plant_id": "PLANT_UCI_CCPP",
        "sensor_id": "CCGT_UNIT01_AMBIENT_TEMP",
        "sensor_type": "AMBIENT_TEMP",
        "reading_value_numeric": 20.5,
        "reading_value": "20.5",
        "unit": "C",
        "event_timestamp": pd.Timestamp("2019-01-01T00:00:00Z"),
        "source_system": "CCPP_REAL_SENSOR_FEED",
        "source_file": "ccpp_sensor_readings.csv",
    }
    row.update(overrides)
    return row


def test_check_nulls_flags_missing_critical_field():
    df = pd.DataFrame([_base_row(), _base_row(reading_id="R2", equipment_id=None)])
    mask = validate.check_nulls(df)
    assert mask.tolist() == [False, True]


def test_check_duplicate_ids_flags_second_occurrence_only():
    df = pd.DataFrame([_base_row(), _base_row()])  # identical reading_id "R1" twice
    mask = validate.check_duplicate_ids(df)
    assert mask.tolist() == [False, True]


@pytest.mark.parametrize(
    "sensor_type,value,expected_out_of_range",
    [
        ("AMBIENT_TEMP", 20.5, False),
        ("AMBIENT_TEMP", 999.0, True),
        ("AMBIENT_TEMP", -50.0, True),
        ("AMBIENT_PRESSURE", 1010.0, False),
        ("AMBIENT_PRESSURE", 5.0, True),
        ("POWER_OUTPUT", 460.0, False),
        ("POWER_OUTPUT", 9999.0, True),
    ],
)
def test_check_out_of_range(sensor_type, value, expected_out_of_range):
    df = pd.DataFrame([_base_row(sensor_type=sensor_type, reading_value_numeric=value)])
    mask = validate.check_out_of_range(df)
    assert bool(mask.iloc[0]) == expected_out_of_range


def test_validate_routes_bad_rows_to_quarantine_not_clean():
    df = pd.DataFrame(
        [
            _base_row(reading_id="R1"),
            _base_row(reading_id="R2", reading_value_numeric=9999.0),  # out of range
            _base_row(reading_id="R3", equipment_id=None),  # null critical field
        ]
    )
    clean, quarantined, report = validate.validate(df)
    assert len(clean) == 1
    assert len(quarantined) == 2
    assert report.total_rows == 3
    assert report.clean_rows == 1
    assert report.quarantined_rows == 2


def test_validate_fails_batch_when_quarantine_rate_exceeds_threshold():
    rows = [_base_row(reading_id=f"R{i}") for i in range(10)]
    # push 3/10 = 30% out of range, well above the 10% batch threshold
    for i in range(3):
        rows[i]["reading_value_numeric"] = 9999.0
    df = pd.DataFrame(rows)
    _, _, report = validate.validate(df)
    assert report.passed is False
    assert any("Quarantine rate" in reason for reason in report.failure_reasons)


def test_check_timestamp_gaps_detects_large_gap():
    times = [
        pd.Timestamp("2019-01-01T00:00:00Z"),
        pd.Timestamp("2019-01-01T01:00:00Z"),
        pd.Timestamp("2019-01-01T08:00:00Z"),  # big gap here (real cadence is 1hr)
    ]
    df = pd.DataFrame(
        [_base_row(reading_id=f"R{i}", event_timestamp=t) for i, t in enumerate(times)]
    )
    gaps = validate.check_timestamp_gaps(df)
    assert len(gaps) == 1
    assert gaps[0]["equipment_id"] == "CCGT_UNIT01"


def test_check_freshness_flags_stale_batch():
    df = pd.DataFrame([_base_row(event_timestamp=pd.Timestamp("2019-01-01T00:00:00Z"))])
    ok, msg = validate.check_freshness(df, now=pd.Timestamp("2026-01-01T00:00:00Z"))
    assert ok is False
    assert "old" in msg
