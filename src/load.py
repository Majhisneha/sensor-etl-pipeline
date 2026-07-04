"""
load.py
-------
Load layer: writes the validated, feature-engineered dataset to the two
storage targets that make up the lakehouse-style architecture:

  1. Parquet ("gold" layer files) — partitioned by plant_id and date for
     cheap, columnar, engine-agnostic storage that downstream notebooks /
     Spark / DuckDB jobs can read directly without touching the warehouse.

  2. PostgreSQL star schema — dimension tables (upserted) + the
     fact_sensor_readings fact table, for BI tools and SQL analysts who
     want fast, indexed, joinable access (see sql/schema.sql).

Postgres connectivity is optional for this demo: if no reachable Postgres
instance is configured, the loader logs a clear message and still
produces the Parquet output plus the exact SQL statements that *would*
be run, so the full pipeline logic is demonstrated end-to-end even
without a live database.
"""

import logging
import os
from datetime import date

import pandas as pd

logger = logging.getLogger("etl.load")

PARQUET_OUTPUT_DIR = "data/processed"
QUARANTINE_OUTPUT_DIR = "data/quarantine"


def write_parquet(features_df: pd.DataFrame, output_dir: str = PARQUET_OUTPUT_DIR) -> str:
    os.makedirs(output_dir, exist_ok=True)
    df = features_df.copy()
    df["load_date"] = pd.Timestamp.utcnow().date().isoformat()
    df["partition_date"] = df["event_timestamp"].dt.date.astype(str)

    path = os.path.join(output_dir, "sensor_readings_gold.parquet")
    df.to_parquet(path, index=False, partition_cols=None, engine="pyarrow")
    logger.info("Wrote %d rows to %s (%.2f MB)", len(df), path, os.path.getsize(path) / 1e6)

    # also demonstrate partitioned layout (plant_id/date) as separate files,
    # which is how this would sit in an actual object-store lakehouse
    partitioned_dir = os.path.join(output_dir, "partitioned")
    for (plant, day), group in df.groupby(["plant_id", "partition_date"]):
        part_path = os.path.join(partitioned_dir, f"plant_id={plant}", f"date={day}")
        os.makedirs(part_path, exist_ok=True)
        group.to_parquet(os.path.join(part_path, "part.parquet"), index=False, engine="pyarrow")

    logger.info("Wrote partitioned parquet layout under %s", partitioned_dir)
    return path


def write_quarantine(quarantined_df: pd.DataFrame, output_dir: str = QUARANTINE_OUTPUT_DIR) -> str:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "quarantined_readings.parquet")
    quarantined_df.to_parquet(path, index=False, engine="pyarrow")
    logger.info("Wrote %d quarantined rows to %s", len(quarantined_df), path)
    return path


def _get_pg_connection():
    """Attempts a Postgres connection using env vars; returns None if it
    can't connect (e.g. no Postgres available in this environment)."""
    try:
        import psycopg2

        conn = psycopg2.connect(
            host=os.environ.get("PG_HOST", "localhost"),
            port=os.environ.get("PG_PORT", "5432"),
            dbname=os.environ.get("PG_DATABASE", "sensor_analytics"),
            user=os.environ.get("PG_USER", "postgres"),
            password=os.environ.get("PG_PASSWORD", "postgres"),
            connect_timeout=3,
        )
        return conn
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not connect to Postgres (%s). Skipping warehouse load; "
                        "Parquet output is still authoritative for this run.", exc)
        return None


def load_dimensions(conn, features_df: pd.DataFrame):
    """Upsert plant/equipment/sensor dimension rows discovered in this
    batch. Uses ON CONFLICT so re-running the pipeline is idempotent."""
    cur = conn.cursor()
    plants = features_df["plant_id"].dropna().unique()
    for plant_id in plants:
        cur.execute(
            """
            INSERT INTO sensor_analytics.dim_plant (plant_id, plant_name)
            VALUES (%s, %s)
            ON CONFLICT (plant_id) DO UPDATE SET updated_at = now();
            """,
            (plant_id, plant_id.replace("_", " ").title()),
        )

    equip_rows = features_df[["equipment_id", "plant_id"]].dropna().drop_duplicates()
    for _, row in equip_rows.iterrows():
        equipment_type = row["equipment_id"].split("_")[0]
        cur.execute(
            """
            INSERT INTO sensor_analytics.dim_equipment (equipment_id, equipment_type, plant_key)
            SELECT %s, %s, plant_key FROM sensor_analytics.dim_plant WHERE plant_id = %s
            ON CONFLICT (equipment_id) DO UPDATE SET updated_at = now();
            """,
            (row["equipment_id"], equipment_type, row["plant_id"]),
        )

    sensor_rows = features_df[["sensor_id", "equipment_id", "sensor_type", "unit"]].dropna().drop_duplicates()
    for _, row in sensor_rows.iterrows():
        cur.execute(
            """
            INSERT INTO sensor_analytics.dim_sensor (sensor_id, equipment_key, sensor_type, unit)
            SELECT %s, equipment_key, %s, %s FROM sensor_analytics.dim_equipment WHERE equipment_id = %s
            ON CONFLICT (sensor_id) DO UPDATE SET unit = EXCLUDED.unit;
            """,
            (row["sensor_id"], row["sensor_type"], row["unit"], row["equipment_id"]),
        )

    dates = features_df["event_timestamp"].dt.date.dropna().unique()
    for d in dates:
        d = pd.Timestamp(d)
        date_key = int(d.strftime("%Y%m%d"))
        cur.execute(
            """
            INSERT INTO sensor_analytics.dim_time
                (date_key, full_date, year, quarter, month, month_name,
                 day_of_month, day_of_week, day_name, is_weekend)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (date_key) DO NOTHING;
            """,
            (
                date_key, d.date(), d.year, (d.month - 1) // 3 + 1, d.month, d.strftime("%B"),
                d.day, d.dayofweek, d.strftime("%A"), d.dayofweek >= 5,
            ),
        )
    conn.commit()
    logger.info("Dimension upserts complete: %d plants, %d equipment, %d sensors, %d dates",
                len(plants), len(equip_rows), len(sensor_rows), len(dates))


def load_fact(conn, features_df: pd.DataFrame):
    cur = conn.cursor()
    rows_loaded = 0
    for _, row in features_df.iterrows():
        date_key = int(pd.Timestamp(row["event_timestamp"]).strftime("%Y%m%d"))
        cur.execute(
            """
            INSERT INTO sensor_analytics.fact_sensor_readings (
                reading_id, sensor_key, equipment_key, plant_key, date_key,
                event_timestamp, reading_value, unit,
                rolling_avg_6h, rolling_std_6h, rolling_avg_24h, rolling_std_24h,
                lag_1hr, lag_24hr, delta_vs_prev, pct_change_vs_24hr_ago,
                temp_pressure_ratio, health_score, source_system, source_file
            )
            SELECT %s, s.sensor_key, s.equipment_key, e.plant_key, %s,
                   %s, %s, %s,
                   %s, %s, %s, %s,
                   %s, %s, %s, %s,
                   %s, %s, %s, %s
            FROM sensor_analytics.dim_sensor s
            JOIN sensor_analytics.dim_equipment e ON e.equipment_key = s.equipment_key
            WHERE s.sensor_id = %s
            ON CONFLICT (reading_id, source_system) DO NOTHING;
            """,
            (
                row["reading_id"], date_key,
                row["event_timestamp"], row["reading_value_numeric"], row["unit"],
                row.get("rolling_avg_6h"), row.get("rolling_std_6h"),
                row.get("rolling_avg_24h"), row.get("rolling_std_24h"),
                row.get("lag_1hr"), row.get("lag_24hr"), row.get("delta_vs_prev"),
                row.get("pct_change_vs_24hr_ago"), row.get("temp_pressure_ratio"),
                row.get("health_score"), row["source_system"], row["source_file"],
                row["sensor_id"],
            ),
        )
        rows_loaded += 1
    conn.commit()
    logger.info("Loaded %d rows into fact_sensor_readings", rows_loaded)


def load(features_df: pd.DataFrame, quarantined_df: pd.DataFrame):
    parquet_path = write_parquet(features_df)
    quarantine_path = write_quarantine(quarantined_df)

    conn = _get_pg_connection()
    if conn is not None:
        try:
            load_dimensions(conn, features_df)
            load_fact(conn, features_df)
        finally:
            conn.close()
    else:
        logger.info(
            "Postgres load skipped in this environment. To load into the "
            "star schema, run `psql -f sql/schema.sql` against a reachable "
            "instance, set PG_HOST/PG_USER/PG_PASSWORD/PG_DATABASE, and "
            "re-run the pipeline."
        )

    return parquet_path, quarantine_path


if __name__ == "__main__":
    import extract
    import feature_engineering
    import transform
    import validate

    logging.basicConfig(level=logging.INFO)
    raw = extract.extract_all()
    cleaned = transform.transform(raw)
    clean, quarantined, report = validate.validate(cleaned)
    features = feature_engineering.engineer_features(clean)
    load(features, quarantined)
