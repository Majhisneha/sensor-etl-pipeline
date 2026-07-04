"""
run_pipeline.py
----------------
Standalone end-to-end runner that executes the full pipeline outside of
Airflow — useful for local development, testing, and (as used here) for
demonstrating the pipeline's actual output. `dags/sensor_etl_dag.py`
orchestrates these same steps in production via Airflow.

Usage:
    python run_pipeline.py
"""

import logging
import sys
import time

sys.path.insert(0, "src")

import extract  # noqa: E402
import feature_engineering  # noqa: E402
import load  # noqa: E402
import transform  # noqa: E402
import validate  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("etl.pipeline")


def main():
    pipeline_start = time.time()
    logger.info("=" * 70)
    logger.info("STARTING SENSOR ETL PIPELINE RUN")
    logger.info("=" * 70)

    t0 = time.time()
    raw_df = extract.extract_all()
    logger.info("EXTRACT complete in %.2fs -> %d raw rows", time.time() - t0, len(raw_df))

    t0 = time.time()
    cleaned_df = transform.transform(raw_df)
    logger.info("TRANSFORM complete in %.2fs -> %d cleaned rows", time.time() - t0, len(cleaned_df))

    t0 = time.time()
    clean_df, quarantined_df, report = validate.validate(cleaned_df)
    logger.info("VALIDATE complete in %.2fs -> %d clean / %d quarantined",
                time.time() - t0, len(clean_df), len(quarantined_df))

    if not report.passed:
        logger.error("Validation gate FAILED: %s", report.failure_reasons)
        logger.error("Halting before load (mirrors Airflow's branch-to-alert path).")
        print_report(report, raw_df, cleaned_df, clean_df, quarantined_df, None, pipeline_start)
        sys.exit(1)

    t0 = time.time()
    features_df = feature_engineering.engineer_features(clean_df)
    logger.info("FEATURE ENGINEERING complete in %.2fs -> %d rows, %d columns",
                time.time() - t0, *features_df.shape)

    t0 = time.time()
    parquet_path, quarantine_path = load.load(features_df, quarantined_df)
    logger.info("LOAD complete in %.2fs -> %s", time.time() - t0, parquet_path)

    print_report(report, raw_df, cleaned_df, clean_df, quarantined_df, features_df, pipeline_start)


def print_report(report, raw_df, cleaned_df, clean_df, quarantined_df, features_df, pipeline_start):
    print("\n" + "=" * 70)
    print("PIPELINE RUN SUMMARY")
    print("=" * 70)
    print(f"  Raw rows extracted:        {len(raw_df):,}")
    print(f"  Rows after cleaning/dedup: {len(cleaned_df):,}")
    print(f"  Clean rows (passed QA):    {len(clean_df):,}")
    print(f"  Quarantined rows:          {len(quarantined_df):,}")
    if features_df is not None:
        print(f"  Feature columns added:     {features_df.shape[1] - clean_df.shape[1]}")
    print(f"  Timestamp gaps detected:   {len(report.timestamp_gaps)}")
    print(f"  Freshness check:           {report.freshness_message}")
    print(f"  Validation gate passed:    {report.passed}")
    if report.failure_reasons:
        print(f"  Failure reasons:           {report.failure_reasons}")
    print(f"  Total pipeline runtime:    {time.time() - pipeline_start:.2f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
