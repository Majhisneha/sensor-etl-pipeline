-- ============================================================================
-- analytics_queries.sql
-- Example downstream analytics queries against the star schema.
-- ============================================================================
SET search_path TO sensor_analytics;

-- ----------------------------------------------------------------------------
-- 1. Fleet-wide equipment health snapshot (latest reading per sensor)
--    Pattern: window function (ROW_NUMBER) + join across all 4 dimensions.
-- ----------------------------------------------------------------------------
WITH latest_reading AS (
    SELECT
        f.*,
        ROW_NUMBER() OVER (
            PARTITION BY f.sensor_key
            ORDER BY f.event_timestamp DESC
        ) AS rn
    FROM fact_sensor_readings f
)
SELECT
    p.plant_id,
    e.equipment_id,
    e.equipment_type,
    s.sensor_type,
    lr.event_timestamp,
    lr.reading_value,
    lr.health_score
FROM latest_reading lr
JOIN dim_sensor s     ON s.sensor_key = lr.sensor_key
JOIN dim_equipment e  ON e.equipment_key = lr.equipment_key
JOIN dim_plant p      ON p.plant_key = lr.plant_key
WHERE lr.rn = 1
ORDER BY lr.health_score ASC NULLS LAST;


-- ----------------------------------------------------------------------------
-- 2. Equipment health trend: 7-day rolling average health score per
--    equipment, day over day.
--    Pattern: CTE + window function (AVG OVER moving frame).
-- ----------------------------------------------------------------------------
WITH daily_health AS (
    SELECT
        e.equipment_id,
        t.full_date,
        AVG(f.health_score) AS avg_daily_health_score
    FROM fact_sensor_readings f
    JOIN dim_equipment e ON e.equipment_key = f.equipment_key
    JOIN dim_time t      ON t.date_key = f.date_key
    WHERE f.health_score IS NOT NULL
    GROUP BY e.equipment_id, t.full_date
)
SELECT
    equipment_id,
    full_date,
    avg_daily_health_score,
    AVG(avg_daily_health_score) OVER (
        PARTITION BY equipment_id
        ORDER BY full_date
        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
    ) AS rolling_7day_health_score
FROM daily_health
ORDER BY equipment_id, full_date;


-- ----------------------------------------------------------------------------
-- 3. Anomaly surfacing: readings whose current value deviates more than
--    3 standard deviations from that sensor's own trailing mean.
--    Pattern: CTE + join, using pre-computed rolling stats from the fact
--    table (populated in feature_engineering.py) rather than recomputing
--    window functions over raw data at query time.
-- ----------------------------------------------------------------------------
WITH scored AS (
    SELECT
        f.reading_key,
        e.equipment_id,
        s.sensor_type,
        f.event_timestamp,
        f.reading_value,
        f.rolling_avg_6h,
        f.rolling_std_6h,
        CASE
            WHEN f.rolling_std_6h > 0
            THEN ABS(f.reading_value - f.rolling_avg_6h) / f.rolling_std_6h
            ELSE 0
        END AS z_score
    FROM fact_sensor_readings f
    JOIN dim_equipment e ON e.equipment_key = f.equipment_key
    JOIN dim_sensor s    ON s.sensor_key = f.sensor_key
)
SELECT *
FROM scored
WHERE z_score > 3
ORDER BY z_score DESC;


-- ----------------------------------------------------------------------------
-- 4. Plant-level data-quality summary: quarantine rate by reason, useful
--    for a pipeline health dashboard alongside the equipment dashboards.
--    Pattern: aggregation + percentage-of-total window function.
-- ----------------------------------------------------------------------------
SELECT
    quarantine_reason,
    COUNT(*) AS quarantined_rows,
    ROUND(
        100.0 * COUNT(*) / SUM(COUNT(*)) OVER (),
        2
    ) AS pct_of_all_quarantined
FROM quarantine_sensor_readings
GROUP BY quarantine_reason
ORDER BY quarantined_rows DESC;


-- ----------------------------------------------------------------------------
-- 5. Equipment ranked by volatility (candidates for maintenance review):
--    average of the 1-hour rolling std, normalized within equipment_type
--    so a naturally-noisier sensor type isn't unfairly flagged.
--    Pattern: CTE + window function (AVG/STDDEV OVER partition) for
--    within-group normalization ("z-score across peers").
-- ----------------------------------------------------------------------------
WITH equip_volatility AS (
    SELECT
        e.equipment_id,
        e.equipment_type,
        AVG(f.rolling_std_6h) AS avg_volatility
    FROM fact_sensor_readings f
    JOIN dim_equipment e ON e.equipment_key = f.equipment_key
    WHERE f.rolling_std_6h IS NOT NULL
    GROUP BY e.equipment_id, e.equipment_type
)
SELECT
    equipment_id,
    equipment_type,
    avg_volatility,
    AVG(avg_volatility) OVER (PARTITION BY equipment_type) AS type_avg_volatility,
    avg_volatility - AVG(avg_volatility) OVER (PARTITION BY equipment_type) AS volatility_vs_peers
FROM equip_volatility
ORDER BY volatility_vs_peers DESC;
