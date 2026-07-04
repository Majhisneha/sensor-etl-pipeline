"""
transform.py
------------
Transformation ("silver") layer.

Takes the raw, unified bronze DataFrame from extract.py and produces a
clean, typed, deduplicated, timezone-normalized DataFrame ready for
validation and star-schema loading.

Split across two engines deliberately, mirroring how the real project
used each tool for what it's best at:

  - pandas: heterogeneous per-source normalization (timestamp parsing
    across mixed string formats, string->numeric coercion, source-specific
    fix-ups). Easier to reason about row-by-row edge cases here.

  - polars: the heavy lifting once the data is uniform — dedup, sorting,
    and groupby-based aggregation prep. Polars' lazy/query engine is much
    faster than pandas at this stage, which matters once you're processing
    weeks of 15-minute-interval, multi-sensor data instead of a 5-day demo.
"""

import logging

import pandas as pd
import polars as pl

logger = logging.getLogger("etl.transform")


def _parse_mixed_timestamp(value) -> pd.Timestamp:
    """Handle both the CSV source's mixed string formats and the JSON
    source's epoch-millisecond ints in one coercion function."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return pd.NaT
    # epoch millis coming from the JSON gateway source arrive as int-like
    if isinstance(value, (int, float)) or (isinstance(value, str) and value.isdigit()):
        try:
            return pd.to_datetime(int(value), unit="ms", utc=True)
        except (ValueError, OverflowError):
            pass
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%m/%d/%Y %H:%M"):
        try:
            return pd.to_datetime(value, format=fmt, utc=True)
        except (ValueError, TypeError):
            continue
    # last resort: let pandas infer, but don't let one bad value kill the batch
    return pd.to_datetime(value, utc=True, errors="coerce")


def _coerce_numeric(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None  # catches "N/A" and similar junk strings


def clean_with_pandas(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Row-level normalization: timestamps, numeric coercion, string
    trimming/casing, and tagging of rows that failed to parse."""
    df = raw_df.copy()

    # CSV source is read with na_filter=False (see extract.py) so junk tokens
    # like "N/A" survive as literal strings rather than being silently
    # coerced to NaN by pandas' default na-detection. Normalize real
    # empty-string cases back to proper NaN here, uniformly across sources.
    df = df.replace("", pd.NA)

    df["equipment_id"] = df["equipment_id"].astype(str).str.strip().str.upper()
    df["plant_id"] = df["plant_id"].astype(str).str.strip().str.upper()
    df["sensor_id"] = df["sensor_id"].astype(str).str.strip().str.upper()
    df["sensor_type"] = df["sensor_type"].astype(str).str.strip().str.upper()
    df["unit"] = df["unit"].astype(str).str.strip().str.upper()

    df["reading_value_numeric"] = df["reading_value"].apply(_coerce_numeric)
    df["event_timestamp"] = df["raw_timestamp"].apply(_parse_mixed_timestamp)

    # raw_timestamp is str (CSV) mixed with int epoch-millis (JSON gateway);
    # now that event_timestamp holds the parsed value, normalize this raw
    # audit column to a uniform string dtype for safe polars/arrow conversion.
    df["raw_timestamp"] = df["raw_timestamp"].astype(str)

    df["is_value_unparseable"] = df["reading_value_numeric"].isna() & df["reading_value"].notna()
    df["is_timestamp_unparseable"] = df["event_timestamp"].isna()

    # The CSV source's raw reading_value column is strings; the JSON
    # source's is native floats. That mix produces an object column
    # pyarrow/polars can't convert cleanly, so normalize it to pandas'
    # nullable "string" dtype now that reading_value_numeric already
    # holds the parsed numeric value we actually need downstream.
    df["reading_value"] = df["reading_value"].astype(str).where(df["reading_value"].notna(), pd.NA).astype("string")

    logger.info(
        "Pandas cleaning pass: %d rows, %d unparseable values, %d unparseable timestamps",
        len(df), df["is_value_unparseable"].sum(), df["is_timestamp_unparseable"].sum(),
    )
    return df


def dedupe_and_sort_with_polars(pandas_df: pd.DataFrame) -> pd.DataFrame:
    """Hand off to polars for the set-oriented work: exact-duplicate
    removal and deterministic sort order, which polars does with a much
    lower memory/time footprint than pandas at scale."""
    pl_df = pl.from_pandas(pandas_df)

    before = pl_df.height

    # Two duplicate concepts, handled distinctly:
    # 1) exact duplicate rows (same reading emitted twice by a source)
    pl_df = pl_df.unique(
        subset=["equipment_id", "sensor_id", "event_timestamp", "reading_value_numeric", "source_system"],
        keep="first",
    )

    # 2) duplicate reading_id values (should be unique per source) -
    # keep the first occurrence but flag that this happened so it can be
    # surfaced in validation rather than silently dropped.
    dup_id_mask = pl_df.select(pl.col("reading_id").is_duplicated()).to_series()
    n_dup_ids = int(dup_id_mask.sum())
    if n_dup_ids:
        logger.warning("%d rows share a duplicate reading_id after exact-dup removal", n_dup_ids)

    pl_df = pl_df.sort(["equipment_id", "sensor_id", "event_timestamp"])

    after = pl_df.height
    logger.info("Polars dedup: %d -> %d rows (%d exact duplicates removed)", before, after, before - after)

    return pl_df.to_pandas()


def transform(raw_df: pd.DataFrame) -> pd.DataFrame:
    cleaned = clean_with_pandas(raw_df)
    deduped = dedupe_and_sort_with_polars(cleaned)
    return deduped


if __name__ == "__main__":
    import extract

    logging.basicConfig(level=logging.INFO)
    raw = extract.extract_all()
    out = transform(raw)
    print(out.shape)
    print(out.head())
