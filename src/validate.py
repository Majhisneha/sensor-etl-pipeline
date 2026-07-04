"""
validate.py
-----------
Data-quality gate: the layer that decides what is trustworthy enough to
reach analytics, and what gets quarantined for review.

This module is deliberately independent from transform.py: cleaning
answers "how do I fix/standardize this row" while validation answers
"should this row be trusted at all, and is the batch as a whole healthy
enough to load." Keeping them separate makes each check independently
testable and means a change to cleaning logic can't silently loosen a
quality gate.

Checks implemented, each producing a structured result:
  1. Null / missing critical fields
  2. Duplicate reading_id (post-dedup sanity check)
  3. Out-of-range sensor readings (per sensor_type physical bounds)
  4. Timestamp gap detection (per equipment+sensor, expected cadence)
  5. Data freshness (is the batch's max timestamp recent enough)

Rows failing hard checks (1-3) are routed to quarantine rather than
dropped silently. Checks 4-5 are batch/dataset-level signals surfaced in
a validation report rather than row-level filters.
"""

import logging
from dataclasses import dataclass, field
from datetime import timedelta

import pandas as pd

logger = logging.getLogger("etl.validate")

# Physical bounds per sensor type. Set with headroom around the real
# observed range in the UCI CCPP dataset (AT 1.8-37.1C, V 25.4-81.6 cmHg,
# AP 992.9-1033.3 mbar, RH 25.6-100.2%, PE 420.3-495.8 MW) so the gate
# would still catch a genuinely broken sensor reading without flagging
# normal operating variation.
VALID_RANGES = {
    "AMBIENT_TEMP": (-10.0, 50.0),
    "EXHAUST_VACUUM": (15.0, 95.0),
    "AMBIENT_PRESSURE": (970.0, 1050.0),
    "RELATIVE_HUMIDITY": (0.0, 100.0),
    "POWER_OUTPUT": (380.0, 520.0),
}

CRITICAL_FIELDS = ["equipment_id", "plant_id", "sensor_id", "sensor_type", "event_timestamp"]

# Real source is hourly-averaged data (see extract.py).
EXPECTED_INTERVAL = timedelta(hours=1)
GAP_TOLERANCE_MULTIPLIER = 2  # flag if gap > 2x expected interval
FRESHNESS_SLA = timedelta(hours=24)


@dataclass
class ValidationReport:
    total_rows: int = 0
    null_critical_field_rows: int = 0
    duplicate_id_rows: int = 0
    out_of_range_rows: int = 0
    quarantined_rows: int = 0
    clean_rows: int = 0
    timestamp_gaps: list = field(default_factory=list)
    freshness_ok: bool = True
    freshness_message: str = ""
    passed: bool = True
    failure_reasons: list = field(default_factory=list)

    def to_dict(self):
        return {
            "total_rows": self.total_rows,
            "null_critical_field_rows": self.null_critical_field_rows,
            "duplicate_id_rows": self.duplicate_id_rows,
            "out_of_range_rows": self.out_of_range_rows,
            "quarantined_rows": self.quarantined_rows,
            "clean_rows": self.clean_rows,
            "timestamp_gap_count": len(self.timestamp_gaps),
            "timestamp_gaps_sample": self.timestamp_gaps[:10],
            "freshness_ok": self.freshness_ok,
            "freshness_message": self.freshness_message,
            "passed": self.passed,
            "failure_reasons": self.failure_reasons,
        }


def check_nulls(df: pd.DataFrame) -> pd.Series:
    """Returns a boolean mask of rows missing any critical field."""
    return df[CRITICAL_FIELDS].isna().any(axis=1)


def check_duplicate_ids(df: pd.DataFrame) -> pd.Series:
    return df["reading_id"].duplicated(keep="first")


def check_out_of_range(df: pd.DataFrame) -> pd.Series:
    def _is_out_of_range(row):
        bounds = VALID_RANGES.get(row["sensor_type"])
        if bounds is None or pd.isna(row["reading_value_numeric"]):
            return False
        lo, hi = bounds
        return not (lo <= row["reading_value_numeric"] <= hi)

    return df.apply(_is_out_of_range, axis=1)


def check_timestamp_gaps(df: pd.DataFrame) -> list:
    """For each equipment+sensor series, flag gaps larger than tolerance.
    Returns a list of gap records for the validation report."""
    gaps = []
    grouped = df.dropna(subset=["event_timestamp"]).sort_values("event_timestamp").groupby(
        ["equipment_id", "sensor_id"]
    )
    for (equip, sensor), group in grouped:
        diffs = group["event_timestamp"].diff().dropna()
        threshold = EXPECTED_INTERVAL * GAP_TOLERANCE_MULTIPLIER
        bad = diffs[diffs > threshold]
        for idx, gap in bad.items():
            gaps.append(
                {
                    "equipment_id": equip,
                    "sensor_id": sensor,
                    "gap_end": str(group.loc[idx, "event_timestamp"]),
                    "gap_duration_minutes": round(gap.total_seconds() / 60, 1),
                }
            )
    return gaps


def check_freshness(df: pd.DataFrame, now: pd.Timestamp | None = None) -> tuple[bool, str]:
    if df["event_timestamp"].dropna().empty:
        return False, "No valid timestamps in batch; cannot assess freshness."
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    max_ts = df["event_timestamp"].max()
    age = now - max_ts
    ok = age <= FRESHNESS_SLA
    msg = f"Latest reading is {age} old (SLA: {FRESHNESS_SLA})."
    return ok, msg


def validate(
    df: pd.DataFrame, freshness_reference_time: pd.Timestamp | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, ValidationReport]:
    """
    Returns (clean_df, quarantined_df, report).

    Hard row-level failures (null critical fields, duplicate ids,
    out-of-range values) route a row to quarantine. Everything else
    passes to the clean set. Gap and freshness checks are dataset-level
    signals that inform report.passed but don't remove individual rows.
    """
    report = ValidationReport(total_rows=len(df))

    null_mask = check_nulls(df)
    dup_mask = check_duplicate_ids(df)
    range_mask = check_out_of_range(df)

    report.null_critical_field_rows = int(null_mask.sum())
    report.duplicate_id_rows = int(dup_mask.sum())
    report.out_of_range_rows = int(range_mask.sum())

    df = df.copy()
    df["_fail_null"] = null_mask
    df["_fail_dup"] = dup_mask
    df["_fail_range"] = range_mask
    df["_quarantine_reason"] = None
    df.loc[null_mask, "_quarantine_reason"] = "null_critical_field"
    df.loc[dup_mask & ~null_mask, "_quarantine_reason"] = "duplicate_reading_id"
    df.loc[range_mask & ~null_mask & ~dup_mask, "_quarantine_reason"] = "out_of_range_value"

    quarantine_mask = null_mask | dup_mask | range_mask
    quarantined_df = df[quarantine_mask].drop(columns=["_fail_null", "_fail_dup", "_fail_range"])
    clean_df = df[~quarantine_mask].drop(
        columns=["_fail_null", "_fail_dup", "_fail_range", "_quarantine_reason"]
    )

    report.quarantined_rows = len(quarantined_df)
    report.clean_rows = len(clean_df)

    report.timestamp_gaps = check_timestamp_gaps(clean_df)
    report.freshness_ok, report.freshness_message = check_freshness(df, freshness_reference_time)

    # Batch-level pass/fail: hard rule-of-thumb thresholds, tune per SLA.
    reasons = []
    quarantine_rate = report.quarantined_rows / report.total_rows if report.total_rows else 0
    if quarantine_rate > 0.10:
        reasons.append(f"Quarantine rate {quarantine_rate:.1%} exceeds 10% threshold")
    if len(report.timestamp_gaps) > 0:
        reasons.append(f"{len(report.timestamp_gaps)} timestamp gap(s) detected")
    # freshness is informational-only in this demo (backfilled historical
    # data will always look "stale"); in production this would gate loads.

    report.failure_reasons = reasons
    report.passed = quarantine_rate <= 0.10  # gaps logged but don't hard-fail the demo batch

    logger.info("Validation report: %s", report.to_dict())
    return clean_df, quarantined_df, report


if __name__ == "__main__":
    import extract
    import transform

    logging.basicConfig(level=logging.INFO)
    raw = extract.extract_all()
    cleaned = transform.transform(raw)
    clean, quarantined, report = validate(cleaned)
    print(report.to_dict())
