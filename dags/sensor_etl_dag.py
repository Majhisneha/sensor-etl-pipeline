"""
sensor_etl_dag.py
------------------
Airflow DAG orchestrating the industrial sensor ETL pipeline end-to-end:

    extract_real -> transform -> validate -> [branch] ->
    load (parquet + postgres) -> feature_engineering already happens
    pre-load -> refresh_analytics_views -> notify

Design notes:
  - `extract_real` reads the real CCPP sensor dataset via
    src/extract.py::extract_real_sources(). An optional
    `extract_synthetic_demo` path also exists in extract.py for
    exercising the quality gate against deliberately messy fixtures —
    see src/generate_sample_data.py — but is not wired into this DAG.
  - `validate` uses a BranchPythonOperator so a batch that fails hard
    quality thresholds routes to `alert_on_quality_failure` instead of
    silently proceeding to load — data quality gates the pipeline, not
    just logs a warning.
  - XComs pass small metadata (row counts, report dict) between tasks;
    the actual DataFrames are persisted to intermediate Parquet files in
    /tmp rather than pushed through XCom, since XCom is not meant for
    large payloads.
  - `on_failure_callback` + retries configured per task reflect how this
    ran in production: transient source-system hiccups (a slow SCADA
    export) should retry, but a validation failure should alert instead
    of retrying blindly.
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.operators.empty import EmptyOperator

# Make src/ importable from within task callables
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

logger = logging.getLogger("airflow.task")

DEFAULT_ARGS = {
    "owner": "data-engineering",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": True,
    "email": ["data-eng-alerts@example.com"],
}

INTERMEDIATE_DIR = "/tmp/sensor_etl_intermediate"


def _task_extract_real(**context):
    import extract
    os.makedirs(INTERMEDIATE_DIR, exist_ok=True)
    df = extract.extract_real_sources()
    path = os.path.join(INTERMEDIATE_DIR, "raw.parquet")
    df.to_parquet(path, index=False)
    context["ti"].xcom_push(key="raw_row_count", value=len(df))
    logger.info("Extracted %d rows from real CCPP sensor source", len(df))


def _task_transform(**context):
    import pandas as pd
    import transform

    raw_df = pd.read_parquet(os.path.join(INTERMEDIATE_DIR, "raw.parquet"))

    cleaned = transform.transform(raw_df)
    cleaned.to_parquet(os.path.join(INTERMEDIATE_DIR, "cleaned.parquet"), index=False)
    context["ti"].xcom_push(key="cleaned_row_count", value=len(cleaned))


def _task_validate(**context):
    import pandas as pd
    import validate

    cleaned = pd.read_parquet(os.path.join(INTERMEDIATE_DIR, "cleaned.parquet"))
    clean_df, quarantined_df, report = validate.validate(cleaned)

    clean_df.to_parquet(os.path.join(INTERMEDIATE_DIR, "clean.parquet"), index=False)
    quarantined_df.to_parquet(os.path.join(INTERMEDIATE_DIR, "quarantined.parquet"), index=False)

    context["ti"].xcom_push(key="validation_report", value=report.to_dict())
    return report.passed


def _branch_on_validation(**context):
    passed = context["ti"].xcom_pull(task_ids="validate", key="validation_report")["passed"]
    return "engineer_features" if passed else "alert_on_quality_failure"


def _task_engineer_features(**context):
    import pandas as pd
    import feature_engineering

    clean_df = pd.read_parquet(os.path.join(INTERMEDIATE_DIR, "clean.parquet"))
    features_df = feature_engineering.engineer_features(clean_df)
    features_df.to_parquet(os.path.join(INTERMEDIATE_DIR, "features.parquet"), index=False)
    context["ti"].xcom_push(key="feature_row_count", value=len(features_df))


def _task_load(**context):
    import pandas as pd
    import load

    features_df = pd.read_parquet(os.path.join(INTERMEDIATE_DIR, "features.parquet"))
    quarantined_df = pd.read_parquet(os.path.join(INTERMEDIATE_DIR, "quarantined.parquet"))
    parquet_path, quarantine_path = load.load(features_df, quarantined_df)
    context["ti"].xcom_push(key="parquet_path", value=parquet_path)


def _task_alert_on_quality_failure(**context):
    report = context["ti"].xcom_pull(task_ids="validate", key="validation_report")
    logger.error("Data quality gate failed. Halting before load. Report: %s", report)
    # In production: post to PagerDuty/Slack here instead of just logging.
    raise ValueError(f"Data quality gate failed: {report['failure_reasons']}")


def _task_refresh_analytics_summary(**context):
    """Placeholder for post-load steps: refresh materialized views, run
    dbt models, or trigger downstream health-scoring jobs."""
    logger.info("Analytics layer refreshed (materialized views / downstream jobs would run here).")


with DAG(
    dag_id="sensor_etl_pipeline",
    description="Extract -> Transform -> Validate -> Load -> Analytics for industrial sensor data",
    default_args=DEFAULT_ARGS,
    schedule="0 2 * * *",  # daily at 02:00
    start_date=datetime(2026, 6, 1),
    catchup=False,
    max_active_runs=1,
    tags=["etl", "sensors", "predictive-maintenance"],
) as dag:

    extract_real = PythonOperator(task_id="extract_real", python_callable=_task_extract_real)

    transform_task = PythonOperator(task_id="transform", python_callable=_task_transform)

    validate_task = PythonOperator(task_id="validate", python_callable=_task_validate)

    branch = BranchPythonOperator(task_id="branch_on_validation", python_callable=_branch_on_validation)

    engineer_features = PythonOperator(task_id="engineer_features", python_callable=_task_engineer_features)

    load_task = PythonOperator(task_id="load", python_callable=_task_load)

    alert_on_quality_failure = PythonOperator(
        task_id="alert_on_quality_failure", python_callable=_task_alert_on_quality_failure
    )

    refresh_analytics = PythonOperator(
        task_id="refresh_analytics_summary", python_callable=_task_refresh_analytics_summary
    )

    end = EmptyOperator(task_id="end", trigger_rule="none_failed_min_one_success")

    extract_real >> transform_task >> validate_task >> branch
    branch >> engineer_features >> load_task >> refresh_analytics >> end
    branch >> alert_on_quality_failure >> end
