-- ============================================================================
-- schema.sql
-- Star schema for industrial sensor analytics (PostgreSQL)
--
-- SensorReadings is the central fact table; Equipment, Plant, Sensor, and
-- Time are dimensions. Grain of the fact table: one row per sensor reading
-- (equipment + sensor + timestamp).
--
-- Design choices:
--   - Surrogate integer keys on dimensions (join performance + stable keys
--     if source natural keys ever get reissued).
--   - date_key on the fact table as an INT (YYYYMMDD) for fast partition-
--     style filtering and easy joins to DimTime without a timestamp cast.
--   - Fact table stores health-score / feature columns produced by
--     feature_engineering.py so analytics queries don't need to
--     re-derive them.
--   - Indexes chosen for the two dominant query patterns: "trend for one
--     equipment over time" and "fleet-wide health at a point in time".
-- ============================================================================

CREATE SCHEMA IF NOT EXISTS sensor_analytics;
SET search_path TO sensor_analytics;

-- ----------------------------------------------------------------------------
-- Dimension: Plant
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dim_plant (
    plant_key       SERIAL PRIMARY KEY,
    plant_id        VARCHAR(50) NOT NULL UNIQUE,   -- natural key, e.g. PLANT_A
    plant_name      VARCHAR(100),
    region          VARCHAR(100),
    timezone        VARCHAR(50) DEFAULT 'UTC',
    created_at      TIMESTAMPTZ DEFAULT now(),
    updated_at      TIMESTAMPTZ DEFAULT now()
);

-- ----------------------------------------------------------------------------
-- Dimension: Equipment
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dim_equipment (
    equipment_key   SERIAL PRIMARY KEY,
    equipment_id    VARCHAR(50) NOT NULL UNIQUE,   -- natural key, e.g. PUMP_101
    equipment_type  VARCHAR(50),                    -- e.g. CCGT (combined-cycle gas turbine unit)
    plant_key       INTEGER REFERENCES dim_plant(plant_key),
    manufacturer    VARCHAR(100),
    install_date    DATE,
    criticality     VARCHAR(20) DEFAULT 'MEDIUM',    -- LOW / MEDIUM / HIGH
    created_at      TIMESTAMPTZ DEFAULT now(),
    updated_at      TIMESTAMPTZ DEFAULT now()
);

-- ----------------------------------------------------------------------------
-- Dimension: Sensor
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dim_sensor (
    sensor_key      SERIAL PRIMARY KEY,
    sensor_id       VARCHAR(100) NOT NULL UNIQUE,   -- natural key, e.g. PUMP_101_TEMPERATURE
    equipment_key   INTEGER REFERENCES dim_equipment(equipment_key),
    sensor_type     VARCHAR(30) NOT NULL,            -- AMBIENT_TEMP / EXHAUST_VACUUM / AMBIENT_PRESSURE / RELATIVE_HUMIDITY / POWER_OUTPUT
    unit            VARCHAR(20),
    valid_min       NUMERIC,
    valid_max       NUMERIC,
    created_at      TIMESTAMPTZ DEFAULT now()
);

-- ----------------------------------------------------------------------------
-- Dimension: Time (pre-populated calendar/time-of-day attributes)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dim_time (
    date_key        INTEGER PRIMARY KEY,             -- YYYYMMDD
    full_date       DATE NOT NULL,
    year            SMALLINT,
    quarter         SMALLINT,
    month           SMALLINT,
    month_name      VARCHAR(20),
    day_of_month    SMALLINT,
    day_of_week     SMALLINT,
    day_name        VARCHAR(20),
    is_weekend      BOOLEAN
);

-- ----------------------------------------------------------------------------
-- Fact: SensorReadings
-- Grain: one row per (sensor, event_timestamp) reading
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS fact_sensor_readings (
    reading_key             BIGSERIAL PRIMARY KEY,
    reading_id              VARCHAR(150) NOT NULL,   -- natural key from source
    sensor_key              INTEGER NOT NULL REFERENCES dim_sensor(sensor_key),
    equipment_key           INTEGER NOT NULL REFERENCES dim_equipment(equipment_key),
    plant_key               INTEGER NOT NULL REFERENCES dim_plant(plant_key),
    date_key                INTEGER NOT NULL REFERENCES dim_time(date_key),
    event_timestamp         TIMESTAMPTZ NOT NULL,

    reading_value           NUMERIC,
    unit                    VARCHAR(20),

    -- engineered features (populated by feature_engineering.py)
    -- windows/lags sized for the real source's hourly sampling cadence
    rolling_avg_6h          NUMERIC,
    rolling_std_6h          NUMERIC,
    rolling_avg_24h         NUMERIC,
    rolling_std_24h         NUMERIC,
    lag_1hr                 NUMERIC,
    lag_24hr                NUMERIC,
    delta_vs_prev           NUMERIC,
    pct_change_vs_24hr_ago  NUMERIC,
    temp_pressure_ratio     NUMERIC,
    health_score            NUMERIC,

    source_system           VARCHAR(50),
    source_file             VARCHAR(255),
    loaded_at               TIMESTAMPTZ DEFAULT now(),

    UNIQUE (reading_id, source_system)
);

-- ----------------------------------------------------------------------------
-- Indexes: tuned for (a) per-equipment time-series scans, and
-- (b) fleet-wide point-in-time health queries.
-- ----------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_fact_equipment_time
    ON fact_sensor_readings (equipment_key, event_timestamp);

CREATE INDEX IF NOT EXISTS idx_fact_sensor_time
    ON fact_sensor_readings (sensor_key, event_timestamp);

CREATE INDEX IF NOT EXISTS idx_fact_date_key
    ON fact_sensor_readings (date_key);

CREATE INDEX IF NOT EXISTS idx_fact_plant_time
    ON fact_sensor_readings (plant_key, event_timestamp);

CREATE INDEX IF NOT EXISTS idx_fact_health_score
    ON fact_sensor_readings (health_score) WHERE health_score IS NOT NULL;

-- Partial index that specifically speeds up "at-risk equipment" dashboards
CREATE INDEX IF NOT EXISTS idx_fact_low_health
    ON fact_sensor_readings (equipment_key, event_timestamp)
    WHERE health_score < 50;

-- ----------------------------------------------------------------------------
-- Data-quality quarantine table (mirrors validate.py's quarantined_df)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS quarantine_sensor_readings (
    quarantine_key      BIGSERIAL PRIMARY KEY,
    reading_id           VARCHAR(150),
    equipment_id          VARCHAR(50),
    plant_id              VARCHAR(50),
    sensor_id             VARCHAR(100),
    sensor_type           VARCHAR(30),
    reading_value_raw     VARCHAR(100),
    raw_timestamp         VARCHAR(100),
    quarantine_reason     VARCHAR(50),
    source_system         VARCHAR(50),
    source_file           VARCHAR(255),
    quarantined_at        TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_quarantine_reason
    ON quarantine_sensor_readings (quarantine_reason);
