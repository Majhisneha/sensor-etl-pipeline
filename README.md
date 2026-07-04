# Industrial Sensor ETL Pipeline

A production-style batch ETL pipeline that turns raw industrial power-plant
sensor data into clean, analytics-ready, time-series datasets for
predictive-maintenance-style analytics.

**Stack:** Python · Pandas · Polars · PostgreSQL · Parquet · Apache Airflow

```
Extract  →  Transform  →  Validate  →  [gate]  →  Feature Engineer  →  Load  →  Analytics
 (real         (clean,       (quality                (rolling avg,      (Parquet +
  sensor        dedupe,       gate — bad               lag, ratios,       Postgres
  data)         normalize)    batches halt              health score)     star schema)
                              before load)
```

## Data source — read this first

This pipeline runs on the **UCI "Combined Cycle Power Plant" (CCPP) dataset**:
9,568 hourly-averaged sensor readings from a real combined-cycle gas/steam
turbine power plant in Turkey, recorded 2006–2011 and published by
Tüfekci & Kaya (*Prediction of full load electrical power output of a base
load operated combined cycle power plant using machine learning methods*,
Int. J. Electrical Power & Energy Systems, 2014).

Every reading (ambient temperature, exhaust vacuum, ambient pressure,
relative humidity, net electrical power output) is a **genuine sensor
measurement**, not synthetic data — sourced from
[`data/raw/real/ccpp_sensor_readings.csv`](data/raw/real/ccpp_sensor_readings.csv).

**One disclosed caveat:** the dataset's publishers shuffled row order for
their own cross-validation testing and never released the original
timestamps. So while every *value* is real, [`src/extract.py`](src/extract.py)
assigns each row a synthetic sequential hourly timestamp (starting at an
arbitrary anchor date) purely so the pipeline's time-series features
(rolling windows, lags, gap detection) have something to operate on. This is
called out explicitly in `extract.py`'s docstring — nothing about it is
hidden in the code.

An optional, clearly-separate synthetic fixture generator
([`src/generate_sample_data.py`](src/generate_sample_data.py)) also exists,
used only to stress-test the validation gate against deliberately messy data
(schema drift, injected bad values, gaps) that the real dataset — being
genuinely clean — doesn't happen to contain. It is **not** part of the
default pipeline run.

## Why this exists

Predictive-maintenance and monitoring systems live or die on trustworthy
sensor data. This project builds the layer that sits between raw plant
telemetry and any downstream health-scoring/ML model: typed, deduplicated,
validated, time-series-feature-engineered data, with **data quality treated
as a first-class pipeline stage**, not an afterthought.

## Architecture

### Lakehouse-style storage
- **Parquet** ("gold" layer, partitioned by `plant_id`/date) — cheap,
  columnar, engine-agnostic. Any notebook, DuckDB, or Spark job can read it
  directly.
- **PostgreSQL star schema** — for BI tools and analysts who want fast,
  indexed SQL access with joins, CTEs, and window functions.

### Star schema
```
                     ┌───────────────┐
                     │   dim_time    │
                     └───────┬───────┘
                             │
┌──────────────┐     ┌───────┴────────────────┐     ┌───────────────┐
│  dim_plant   │─────│  fact_sensor_readings  │─────│  dim_equipment│
└──────────────┘     │  (grain: 1 row per     │     └───────┬───────┘
                      │   sensor reading)      │             │
                      └───────┬────────────────┘     ┌───────┴───────┐
                              │                       │  dim_sensor   │
                              └───────────────────────┴───────────────┘
```
Fact table carries the raw reading **and** the pre-computed engineered
features (rolling averages, lags, ratios, health score) so analytics queries
don't have to re-derive them. See [`sql/schema.sql`](sql/schema.sql).

### Why Pandas *and* Polars
- **Pandas** handles row-level normalization — timestamp construction,
  string→numeric coercion — where explicit, readable row logic matters more
  than raw speed.
- **Polars** takes over once the data is uniform, for the heavier
  set-oriented work (deduplication, sorting) where its lazy query engine is
  materially faster than pandas at scale.

### Orchestration (Airflow)
[`dags/sensor_etl_dag.py`](dags/sensor_etl_dag.py) runs the pipeline daily:
extract → transform → validate → **branch**: a batch that fails the quality
gate routes to an alert task instead of silently proceeding to load →
feature engineering → load (Parquet + Postgres) → analytics refresh.

## Data quality as a first-class layer

[`src/validate.py`](src/validate.py) is independent from cleaning logic on
purpose — cleaning answers "how do I fix this row," validation answers
"should this row be trusted at all." Checks:

| Check | Type | Action |
|---|---|---|
| Null critical fields | row-level | quarantine |
| Duplicate `reading_id` | row-level | quarantine |
| Out-of-range readings (per sensor-type physical bounds) | row-level | quarantine |
| Timestamp gaps vs. expected sampling interval | dataset-level | reported, surfaced |
| Freshness (latest reading vs. SLA) | dataset-level | reported, surfaced |

A batch whose quarantine rate exceeds a configured threshold **fails the
validation gate** and halts before load — mirrored in the Airflow DAG as a
branch to an alerting task rather than a load with bad data slipping through.

Running the gate against the real dataset actually caught something
genuine: **55 relative-humidity readings slightly above 100%** (up to
100.16%), a real sensor-calibration artifact near saturation, not an
injected fault. It's a small thing, but it's the kind of result you only get
by running validation logic against real instrumentation data instead of a
dataset engineered to already be clean.

## Feature engineering for predictive maintenance

[`src/feature_engineering.py`](src/feature_engineering.py) builds the signals
that make raw point-in-time readings useful for health scoring, sized for
this dataset's real hourly sampling cadence:
- Rolling averages/std (6h, 24h windows) per equipment+sensor
- Lag features (1 hr, 24 hr) and delta/percent-change vs. prior readings
- A cross-sensor ratio (ambient temperature / exhaust vacuum) — some failure
  modes show up as a ratio shift before either metric alone leaves its
  normal range
- A simple, explainable composite `health_score` heuristic — demonstrates
  the shape a trained model would eventually replace this with

## Analytics layer

[`sql/analytics_queries.sql`](sql/analytics_queries.sql) — fleet-wide health
snapshots, rolling health trends, anomaly surfacing via z-scores,
data-quality summaries, and peer-normalized volatility rankings, using CTEs,
window functions (`ROW_NUMBER`, `AVG ... OVER`), and joins across all four
dimensions.

## Project layout

```
sensor-etl-pipeline/
├── data/
│   └── raw/real/ccpp_sensor_readings.csv   # real UCI CCPP sensor data
├── src/
│   ├── extract.py                 # bronze layer: real CCPP source (+ optional synthetic demo path)
│   ├── generate_sample_data.py    # OPTIONAL messy-fixture generator, not used by default
│   ├── transform.py               # silver layer: clean, coerce, dedupe (pandas + polars)
│   ├── validate.py                # data-quality gate
│   ├── feature_engineering.py     # rolling/lag/ratio features + health score
│   └── load.py                    # write to Parquet + PostgreSQL star schema
├── dags/
│   └── sensor_etl_dag.py          # Airflow orchestration
├── sql/
│   ├── schema.sql                 # star schema DDL + indexes
│   └── analytics_queries.sql      # example downstream analytics queries
├── config/
│   └── config.yaml                # thresholds, ranges, paths
├── tests/
│   └── test_validate.py           # unit tests for the quality gate
├── run_pipeline.py                # standalone end-to-end runner (no Airflow needed)
└── requirements.txt
```

## Running it

```bash
pip install -r requirements.txt

# 1. Run the full pipeline end-to-end against the real CCPP dataset
python run_pipeline.py

# 2. (optional) load into a real Postgres instance
export PG_HOST=localhost PG_USER=postgres PG_PASSWORD=postgres PG_DATABASE=sensor_analytics
psql -h $PG_HOST -U $PG_USER -d $PG_DATABASE -f sql/schema.sql
python run_pipeline.py

# 3. Run the test suite
pytest tests/ -v

# 4. (optional) generate messy synthetic fixtures to stress-test validate.py
python src/generate_sample_data.py
```

Actual run output against the real data:
```
  Raw rows extracted:        47,840   (9,568 hours x 5 sensors, melted to long format)
  Rows after cleaning/dedup: 47,840   (0 exact duplicates — real dataset is well-formed)
  Clean rows (passed QA):    47,785
  Quarantined rows:          55       (real RH readings slightly >100%, a calibration artifact)
  Feature columns added:     10
  Timestamp gaps detected:   1
  Validation gate passed:    True
  Total pipeline runtime:    ~30s
```

To run on Airflow: copy `dags/sensor_etl_dag.py` and `src/` into your Airflow
`dags/` folder (or mount `src/` on `PYTHONPATH`), then enable the
`sensor_etl_pipeline` DAG.

## Outcomes / learnings

- Reshaping a real, wide-format sensor dataset into a long-format,
  star-schema-ready fact table end to end, with a working quality gate,
  surfaced a genuine data-quality issue (out-of-bound relative-humidity
  readings) that a purely synthetic dataset wouldn't have contained.
- Star-schema modeling + targeted indexing (equipment+time, sensor+time,
  partial index on low health scores) is designed to make fleet-health and
  trend queries noticeably faster than querying flat, ungoverned tables.
- **Biggest lesson:** most of the real engineering risk in a data pipeline
  lives in the validation and modeling layers, not the transformation logic.
  A pipeline that's technically correct end-to-end is still risky in
  production if downstream consumers can't trust — or efficiently query —
  what it produces. The other lesson: even a dataset billed as "clean" by
  its publishers can still fail a well-designed quality gate, which is
  exactly why that gate needs to exist independently of cleaning logic.

## Extending this

- Swap in a live SCADA/IoT feed with real timestamps — `extract.py`'s
  `extract_real_sources()` is the only place that needs source-specific
  changes; the rest of the pipeline is source-agnostic long-format data.
- Replace `health_score`'s heuristic with a trained model consuming the same
  engineered features (rolling stats, lags, ratios) — the feature contract
  is already model-ready.
- Add a `dbt` layer on top of the Postgres star schema for versioned,
  testable analytics transformations if the SQL layer grows past raw queries.

## Citation

Pınar Tüfekci, *Prediction of full load electrical power output of a base
load operated combined cycle power plant using machine learning methods*,
International Journal of Electrical Power & Energy Systems, Vol. 60, 2014,
pp. 126–140.

Heysem Kaya, Pınar Tüfekci, Sadık Fikret Gürgen, *Local and Global Learning
Methods for Predicting Power of a Combined Gas & Steam Turbine*, ICETCEE
2012, pp. 13–18.

Dataset: UCI Machine Learning Repository — Combined Cycle Power Plant Data Set.
