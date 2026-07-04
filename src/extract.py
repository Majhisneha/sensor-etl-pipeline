"""
extract.py
----------
Extraction layer of the pipeline.

Responsibility: pull raw data from the source system into a single,
still-raw, but *structurally* unified pandas DataFrame. No cleaning or
business logic here — only reading + light reshaping so downstream steps
have one common shape to work with. This mirrors how a real "bronze"
layer in a lakehouse is built: land the data close to its original form,
but normalize container format (wide CSV -> long-format DataFrame).

DATA SOURCE (real-world data — read this before assuming otherwise):
----------------------------------------------------------------------
The primary source is the UCI "Combined Cycle Power Plant" dataset
(data/raw/real/ccpp_sensor_readings.csv): 9,568 hourly-averaged sensor
readings collected from a real combined-cycle gas/steam turbine power
plant in Turkey over 2006-2011, published by Tufekci & Kaya (2012/2014).
Every sensor value in that file (ambient temperature, exhaust vacuum,
ambient pressure, relative humidity, net electrical power output) is a
genuine measurement, not synthetic/simulated data.

One caveat, stated plainly: the publishers shuffled the row order for
their own 5x2-fold cross-validation testing and did not release the
original timestamps. So while every *reading value* is real, the
per-row event_timestamp assigned below is a synthetic sequential hourly
index we generate ourselves purely so the rest of the pipeline (rolling
windows, lag features, gap detection) has something to operate on. This
is disclosed in the README as well.

A second, purely synthetic data path (extract_synthetic_demo_sources)
is also included further down. It is NOT used by the default pipeline
run — it exists only as an optional stress-test fixture for exercising
edge cases (schema drift between two source systems, injected corrupt
values, sensor gaps) that the clean real dataset happens not to contain.
See generate_sample_data.py.
"""

import logging
import os

import pandas as pd

logger = logging.getLogger("etl.extract")

REAL_SOURCE_CSV = "data/raw/real/ccpp_sensor_readings.csv"

# Single real equipment unit this dataset was measured on.
PLANT_ID = "PLANT_UCI_CCPP"
EQUIPMENT_ID = "CCGT_UNIT01"  # Combined-Cycle Gas Turbine, Unit 01
SOURCE_SYSTEM = "CCPP_REAL_SENSOR_FEED"

# Synthetic sequencing only (see module docstring): the real dataset's
# rows carry no published timestamp, so we lay them out as consecutive
# hourly readings starting at this anchor. Every VALUE is still real.
SYNTHETIC_SEQUENCE_START = pd.Timestamp("2019-01-01T00:00:00Z")
SYNTHETIC_SEQUENCE_INTERVAL = pd.Timedelta(hours=1)

# Column -> (sensor_type, unit) mapping for the real CCPP source file.
CCPP_COLUMN_MAP = {
    "AT": ("AMBIENT_TEMP", "C"),
    "V": ("EXHAUST_VACUUM", "CMHG"),
    "AP": ("AMBIENT_PRESSURE", "MBAR"),
    "RH": ("RELATIVE_HUMIDITY", "PCT"),
    "PE": ("POWER_OUTPUT", "MW"),
}

COMMON_COLUMNS = [
    "reading_id",
    "equipment_id",
    "plant_id",
    "sensor_id",
    "sensor_type",
    "reading_value",
    "unit",
    "raw_timestamp",
    "source_system",
    "source_file",
]


def extract_real_sources(path: str = REAL_SOURCE_CSV) -> pd.DataFrame:
    """Read the real CCPP sensor dataset and melt it from wide (one row
    per hour, one column per sensor) into the pipeline's common
    long-format bronze schema (one row per sensor reading)."""
    wide = pd.read_csv(path)
    logger.info("Read %d real hourly records from %s", len(wide), path)

    wide = wide.reset_index().rename(columns={"index": "hour_index"})
    wide["raw_timestamp"] = wide["hour_index"].apply(
        lambda i: (SYNTHETIC_SEQUENCE_START + i * SYNTHETIC_SEQUENCE_INTERVAL).isoformat()
    )

    records = []
    source_file = os.path.basename(path)
    for _, row in wide.iterrows():
        for col, (sensor_type, unit) in CCPP_COLUMN_MAP.items():
            sensor_id = f"{EQUIPMENT_ID}_{sensor_type}"
            records.append(
                {
                    "reading_id": f"CCPP-{int(row['hour_index']):05d}-{sensor_type}",
                    "equipment_id": EQUIPMENT_ID,
                    "plant_id": PLANT_ID,
                    "sensor_id": sensor_id,
                    "sensor_type": sensor_type,
                    "reading_value": row[col],
                    "unit": unit,
                    "raw_timestamp": row["raw_timestamp"],
                    "source_system": SOURCE_SYSTEM,
                    "source_file": source_file,
                }
            )

    df = pd.DataFrame.from_records(records, columns=COMMON_COLUMNS)
    logger.info(
        "Melted into %d long-format bronze rows (%d hours x %d sensors)",
        len(df), len(wide), len(CCPP_COLUMN_MAP),
    )
    return df


# ----------------------------------------------------------------------------
# Optional synthetic demo/stress-test path — NOT used by extract_all() below.
# Kept only so schema-drift / data-quality-gate logic can be exercised against
# deliberately messy fixtures. See generate_sample_data.py to (re)generate.
# ----------------------------------------------------------------------------
SYNTHETIC_CSV_GLOB = "data/synthetic_demo/csv/*.csv"
SYNTHETIC_JSON_GLOB = "data/synthetic_demo/json/*.json"


def extract_synthetic_demo_sources() -> pd.DataFrame:
    import glob
    import json

    frames = []
    for path in sorted(glob.glob(SYNTHETIC_CSV_GLOB)):
        try:
            df = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
            df["raw_timestamp"] = df["timestamp"]
            df["source_system"] = "SYNTHETIC_SCADA_CSV_DEMO"
            df["source_file"] = os.path.basename(path)
            frames.append(df[COMMON_COLUMNS])
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to read synthetic demo CSV %s: %s", path, exc)

    records = []
    for path in sorted(glob.glob(SYNTHETIC_JSON_GLOB)):
        try:
            with open(path) as f:
                payload = json.load(f)
            for i, event in enumerate(payload.get("events", [])):
                records.append(
                    {
                        "reading_id": f"GW-{os.path.basename(path)}-{i}",
                        "equipment_id": event.get("device_id"),
                        "plant_id": event.get("site"),
                        "sensor_id": f"{event.get('device_id')}_{str(event.get('metric')).upper()}",
                        "sensor_type": str(event.get("metric")).upper() if event.get("metric") else None,
                        "reading_value": event.get("value"),
                        "unit": event.get("uom"),
                        "raw_timestamp": event.get("event_time_epoch_ms"),
                        "source_system": "SYNTHETIC_IOT_GATEWAY_DEMO",
                        "source_file": os.path.basename(path),
                    }
                )
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to read synthetic demo JSON %s: %s", path, exc)

    json_df = pd.DataFrame.from_records(records, columns=COMMON_COLUMNS) if records else pd.DataFrame(columns=COMMON_COLUMNS)
    csv_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COMMON_COLUMNS)
    return pd.concat([csv_df, json_df], ignore_index=True)


def extract_all(mode: str = "real") -> pd.DataFrame:
    """Extract the bronze-layer frame. mode="real" (default) reads the
    genuine UCI CCPP sensor data; mode="synthetic_demo" reads the
    optional messy fixtures instead, for exercising edge cases."""
    if mode == "synthetic_demo":
        combined = extract_synthetic_demo_sources()
    else:
        combined = extract_real_sources()
    logger.info("Extracted %d total raw rows (mode=%s)", len(combined), mode)
    return combined


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = extract_all()
    print(df.shape)
    print(df.head())
