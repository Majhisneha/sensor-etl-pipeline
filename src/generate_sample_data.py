"""
NOTE: This is an OPTIONAL synthetic stress-test fixture generator.
The default pipeline run (run_pipeline.py) does NOT use this — it reads
real sensor data via src/extract.py::extract_real_sources(). This file
exists only to produce deliberately messy fixtures (schema drift, bad
values, gaps) for exercising src/validate.py's data-quality gate in
tests, since the real CCPP dataset is clean and does not naturally
contain those problems. Run explicitly with:
    python src/generate_sample_data.py
then point extract.extract_all(mode="synthetic_demo") at the result.

generate_sample_data.py
------------------------
Simulates raw, inconsistent industrial sensor data arriving from multiple
source systems:

  - CSV exports from 3 "plants" (PLANT_A, PLANT_B, PLANT_C) — legacy SCADA
    style exports, one file per plant per day.
  - JSON stream dumps from a newer IoT gateway (sensor_gateway_*.json).

Both sources intentionally contain the kinds of problems a real pipeline has
to deal with: nulls, duplicate readings, out-of-range values, inconsistent
timestamp formats/timezones, missing sensors for stretches of time (gaps),
and schema drift (JSON source uses different field names than CSV source).

Run:
    python src/generate_sample_data.py
"""

import csv
import json
import os
import random
from datetime import datetime, timedelta, timezone

random.seed(42)

RAW_CSV_DIR = "data/synthetic_demo/csv"
RAW_JSON_DIR = "data/synthetic_demo/json"

PLANTS = ["PLANT_A", "PLANT_B", "PLANT_C"]
EQUIPMENT_BY_PLANT = {
    "PLANT_A": ["PUMP_101", "PUMP_102", "COMPRESSOR_201"],
    "PLANT_B": ["MOTOR_301", "MOTOR_302", "TURBINE_401"],
    "PLANT_C": ["PUMP_501", "COMPRESSOR_502", "MOTOR_503"],
}
SENSOR_TYPES = ["TEMPERATURE", "PRESSURE", "VIBRATION", "RPM"]

# Roughly realistic operating ranges per sensor type (used to generate
# "normal" data, and to intentionally inject out-of-range outliers).
NORMAL_RANGES = {
    "TEMPERATURE": (55.0, 95.0),   # deg C
    "PRESSURE": (80.0, 150.0),     # PSI
    "VIBRATION": (0.1, 4.5),       # mm/s
    "RPM": (1200, 3600),           # revolutions/min
}

START_TIME = datetime(2026, 6, 1, tzinfo=timezone.utc)
DAYS = 5
INTERVAL_MINUTES = 15


def _reading_value(sensor_type):
    lo, hi = NORMAL_RANGES[sensor_type]
    return round(random.uniform(lo, hi), 2)


def _maybe_corrupt(value, sensor_type):
    """Randomly corrupt a value to simulate real-world messiness."""
    roll = random.random()
    if roll < 0.03:
        return None  # missing reading
    if roll < 0.05:
        lo, hi = NORMAL_RANGES[sensor_type]
        # out-of-range spike/dropout
        return round(random.choice([lo * 0.1, hi * 3.5]), 2)
    if roll < 0.06:
        return "N/A"  # bad string in numeric field
    return value


def generate_csv_sources():
    os.makedirs(RAW_CSV_DIR, exist_ok=True)
    for plant in PLANTS:
        for day in range(DAYS):
            file_date = (START_TIME + timedelta(days=day)).strftime("%Y%m%d")
            path = os.path.join(RAW_CSV_DIR, f"{plant}_{file_date}.csv")
            rows = []
            ts = START_TIME + timedelta(days=day)
            end = ts + timedelta(days=1)
            reading_id = 0
            while ts < end:
                for equip in EQUIPMENT_BY_PLANT[plant]:
                    for sensor_type in SENSOR_TYPES:
                        # simulate a sensor outage: skip a chunk of readings
                        # for one equipment/sensor combo on day 3 (gap test)
                        if (
                            plant == "PLANT_A"
                            and equip == "PUMP_101"
                            and sensor_type == "TEMPERATURE"
                            and day == 2
                            and 6 <= ts.hour < 10
                        ):
                            continue

                        reading_id += 1
                        value = _maybe_corrupt(_reading_value(sensor_type), sensor_type)
                        sensor_id = f"{equip}_{sensor_type}"

                        # inconsistent timestamp formatting across rows
                        # (simulates legacy exports where formats drift)
                        if random.random() < 0.15:
                            ts_str = ts.strftime("%m/%d/%Y %H:%M")
                        else:
                            ts_str = ts.strftime("%Y-%m-%dT%H:%M:%S")

                        rows.append(
                            {
                                "reading_id": f"{plant}-{file_date}-{reading_id}",
                                "equipment_id": equip,
                                "plant_id": plant,
                                "sensor_id": sensor_id,
                                "sensor_type": sensor_type,
                                "reading_value": value,
                                "unit": {
                                    "TEMPERATURE": "C",
                                    "PRESSURE": "PSI",
                                    "VIBRATION": "MM_S",
                                    "RPM": "RPM",
                                }[sensor_type],
                                "timestamp": ts_str,
                            }
                        )

                        # inject a handful of exact duplicate rows
                        if random.random() < 0.01:
                            rows.append(dict(rows[-1]))

                ts += timedelta(minutes=INTERVAL_MINUTES)

            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"wrote {path} ({len(rows)} rows)")


def generate_json_sources():
    """Simulates a newer IoT gateway with different field names (schema
    drift vs. the CSV source) and epoch-millisecond timestamps."""
    os.makedirs(RAW_JSON_DIR, exist_ok=True)
    gateway_equipment = ["COMPRESSOR_201", "TURBINE_401", "COMPRESSOR_502"]

    for day in range(DAYS):
        file_date = (START_TIME + timedelta(days=day)).strftime("%Y%m%d")
        path = os.path.join(RAW_JSON_DIR, f"sensor_gateway_{file_date}.json")
        events = []
        ts = START_TIME + timedelta(days=day)
        end = ts + timedelta(days=1)
        while ts < end:
            for equip in gateway_equipment:
                plant = next(p for p, eqs in EQUIPMENT_BY_PLANT.items() if equip in eqs)
                for sensor_type in SENSOR_TYPES:
                    value = _maybe_corrupt(_reading_value(sensor_type), sensor_type)
                    events.append(
                        {
                            "device_id": equip,
                            "site": plant,
                            "metric": sensor_type.lower(),
                            "value": value,
                            "uom": {
                                "TEMPERATURE": "C",
                                "PRESSURE": "PSI",
                                "VIBRATION": "MM_S",
                                "RPM": "RPM",
                            }[sensor_type],
                            "event_time_epoch_ms": int(ts.timestamp() * 1000),
                        }
                    )
            ts += timedelta(minutes=INTERVAL_MINUTES)

        with open(path, "w") as f:
            json.dump({"events": events}, f, indent=2)
        print(f"wrote {path} ({len(events)} events)")


if __name__ == "__main__":
    generate_csv_sources()
    generate_json_sources()
    print("\nSample raw data generation complete.")
