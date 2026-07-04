"""
feature_engineering.py
-----------------------
Builds analytics-ready, equipment-health-oriented features on top of the
validated clean dataset. These features are what make the difference
between "clean data" and "data that's actually useful for predictive
maintenance" — raw point-in-time readings don't tell you much about
degradation trends on their own.

Features engineered:
  - Rolling averages (1hr / 4hr windows) per equipment+sensor, to smooth
    noise and reveal drift.
  - Lag features (previous reading, reading 1hr ago) so downstream models
    can learn from recent trajectory, not just the current value.
  - Cross-sensor ratios (temperature/pressure) per equipment+timestamp,
    since certain failure modes show up as a ratio shift before either
    raw metric alone leaves its normal range.
  - A simple composite "health_score" heuristic combining rate-of-change
    and out-of-band proximity, to demonstrate how these features feed a
    downstream health-scoring model.

All windowing is done per (equipment_id, sensor_id) group, sorted by
event_timestamp, matching how the star schema's fact table is queried.
"""

import logging

import pandas as pd

logger = logging.getLogger("etl.features")

ROLLING_WINDOWS = {"6h": "6h", "24h": "24h"}
LAG_PERIODS_HOURS = [1, 24]  # hours; matches the real dataset's hourly sampling


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["equipment_id", "sensor_id", "event_timestamp"]).copy()
    df = df.set_index("event_timestamp")

    outputs = []
    for (equip, sensor), group in df.groupby(["equipment_id", "sensor_id"]):
        g = group.copy()
        for label, window in ROLLING_WINDOWS.items():
            g[f"rolling_avg_{label}"] = (
                g["reading_value_numeric"].rolling(window, min_periods=1).mean()
            )
            g[f"rolling_std_{label}"] = (
                g["reading_value_numeric"].rolling(window, min_periods=1).std()
            )
        outputs.append(g)

    result = pd.concat(outputs).reset_index()
    return result


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["equipment_id", "sensor_id", "event_timestamp"]).copy()
    grouped = df.groupby(["equipment_id", "sensor_id"])["reading_value_numeric"]

    # each reading is 1 hour apart, so 1 lag step = 1hr, 24 steps = 24hr
    df["lag_1hr"] = grouped.shift(1)
    df["lag_24hr"] = grouped.shift(24)
    df["delta_vs_prev"] = df["reading_value_numeric"] - df["lag_1hr"]
    df["pct_change_vs_24hr_ago"] = (
        (df["reading_value_numeric"] - df["lag_24hr"]) / df["lag_24hr"].replace(0, pd.NA)
    ) * 100
    return df


def add_cross_sensor_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot to wide per (equipment, timestamp) to compute temperature/
    pressure ratio, then merge back onto the long-format fact rows."""
    pivot = df.pivot_table(
        index=["equipment_id", "event_timestamp"],
        columns="sensor_type",
        values="reading_value_numeric",
        aggfunc="mean",
    ).reset_index()

    # AMBIENT_TEMP / EXHAUST_VACUUM: a temperature-to-(inverse-)pressure
    # style ratio for this plant — exhaust vacuum is measured in cmHg,
    # a pressure-related unit, so this plays the same structural role
    # the original temp/pressure ratio played for the pump/compressor demo.
    if "AMBIENT_TEMP" in pivot.columns and "EXHAUST_VACUUM" in pivot.columns:
        pivot["temp_pressure_ratio"] = pivot["AMBIENT_TEMP"] / pivot["EXHAUST_VACUUM"].replace(0, pd.NA)
    else:
        pivot["temp_pressure_ratio"] = pd.NA

    ratio_df = pivot[["equipment_id", "event_timestamp", "temp_pressure_ratio"]]
    return df.merge(ratio_df, on=["equipment_id", "event_timestamp"], how="left")


def add_health_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Simple, explainable composite heuristic (0-100, higher = healthier)
    for demo purposes. Combines:
      - how close the reading sits to the edge of its valid range
      - how volatile the recent 1hr rolling std is relative to the mean

    A production system would replace this with a trained model, but the
    engineered features above (rolling stats, lags, ratios) are exactly
    the inputs such a model would consume.
    """
    from validate import VALID_RANGES  # local import avoids a circular dep at module load

    def _score(row):
        bounds = VALID_RANGES.get(row["sensor_type"])
        val = row["reading_value_numeric"]
        if bounds is None or pd.isna(val):
            return None
        lo, hi = bounds
        span = hi - lo
        # proximity_penalty: 0 at range center, up to 1 at the edges
        center = (lo + hi) / 2
        proximity_penalty = min(abs(val - center) / (span / 2), 1.0)

        std = row.get("rolling_std_6h")
        mean = row.get("rolling_avg_6h")
        volatility_penalty = 0.0
        if pd.notna(std) and pd.notna(mean) and mean not in (0, None):
            volatility_penalty = min(abs(std / mean), 1.0)

        score = 100 * (1 - 0.7 * proximity_penalty - 0.3 * volatility_penalty)
        return max(0.0, round(score, 1))

    df["health_score"] = df.apply(_score, axis=1)
    return df


def engineer_features(clean_df: pd.DataFrame) -> pd.DataFrame:
    df = add_rolling_features(clean_df)
    df = add_lag_features(df)
    df = add_cross_sensor_ratios(df)
    df = add_health_score(df)
    logger.info("Feature engineering complete: %d rows, %d columns", *df.shape)
    return df


if __name__ == "__main__":
    import extract
    import transform
    import validate

    logging.basicConfig(level=logging.INFO)
    raw = extract.extract_all()
    cleaned = transform.transform(raw)
    clean, quarantined, report = validate.validate(cleaned)
    features = engineer_features(clean)
    print(features.shape)
    print(features[["equipment_id", "sensor_type", "reading_value_numeric",
                     "rolling_avg_1h", "lag_15min", "temp_pressure_ratio",
                     "health_score"]].head(10))
