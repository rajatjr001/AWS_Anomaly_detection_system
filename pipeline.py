"""Data preparation, time-aware features, and anomaly detectors for the AWS project."""

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

SENSOR_COLS = [
    "temperature", "humidity", "pressure", "rainfall",
    "wind_speed", "wind_direction"
]

# Wind direction is represented as sine/cosine because it is circular data.
FEATURE_COLUMNS = [
    "temperature", "humidity", "pressure", "rainfall", "wind_speed",
    "wind_direction_sin", "wind_direction_cos",
    "temp_change_1h", "humidity_change_1h", "pressure_change_3h",
    "temp_roll_mean_6h", "pressure_roll_std_6h",
]

PHYSICAL_LIMITS = {
    "temperature": (-40, 55),
    "humidity": (0, 100),
    "pressure": (870, 1085),
    "rainfall": (0, 500),
    "wind_speed": (0, 100),
    "wind_direction": (0, 360),
}

STEP_MINUTES = 15
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
ARCHIVE_VARS = {
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "surface_pressure": "pressure",
    "precipitation": "rainfall",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_direction",
}


def _utc_naive(values):
    """Convert timestamps to timezone-naive UTC pandas timestamps."""
    return pd.to_datetime(values, utc=True, errors="coerce").dt.tz_convert(None)


def fetch_openmeteo_history(latitude, longitude, n_days=365, lag_days=7):
    """Fetch hourly archive data and interpolate onto a 15-minute grid."""
    end = (
        pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=lag_days)
    ).tz_localize(None).normalize()
    start = end - pd.Timedelta(days=n_days)
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "hourly": ",".join(ARCHIVE_VARS),
        "timezone": "UTC",
    }
    response = requests.get(ARCHIVE_URL, params=params, timeout=60)
    response.raise_for_status()
    hourly = response.json()["hourly"]

    frame = pd.DataFrame({"timestamp": pd.to_datetime(hourly["time"], utc=True).tz_convert(None)})
    for api_name, column in ARCHIVE_VARS.items():
        frame[column] = pd.to_numeric(pd.Series(hourly[api_name]), errors="coerce")

    # Interpolate direction on the unit circle, not as a straight numeric value.
    radians = np.deg2rad(frame["wind_direction"])
    frame["_wind_sin"] = np.sin(radians)
    frame["_wind_cos"] = np.cos(radians)
    frame = frame.dropna(subset=SENSOR_COLS + ["_wind_sin", "_wind_cos"])
    frame = frame.set_index("timestamp").sort_index()

    grid = frame[[
        "temperature", "humidity", "pressure", "rainfall", "wind_speed",
        "_wind_sin", "_wind_cos"
    ]].resample(f"{STEP_MINUTES}min").interpolate(method="time")
    grid["wind_direction"] = (
        np.rad2deg(np.arctan2(grid["_wind_sin"], grid["_wind_cos"])) % 360
    )
    grid = grid.dropna().reset_index()
    grid[SENSOR_COLS] = grid[SENSOR_COLS].round(3)
    return grid[["timestamp"] + SENSOR_COLS]


def generate_synthetic_aws_data(n_days=30, freq_minutes=STEP_MINUTES,
                                anomaly_fraction=0.02, seed=42):
    """Generate a fallback weather baseline only if archive download fails."""
    rng = np.random.default_rng(seed)
    end = pd.Timestamp.now(tz="UTC").tz_localize(None).floor(f"{freq_minutes}min")
    timestamps = pd.date_range(
        end=end,
        periods=n_days * 24 * 60 // freq_minutes,
        freq=f"{freq_minutes}min",
    )
    n = len(timestamps)
    day_of_year = timestamps.dayofyear.values
    local_hour = (timestamps.hour.values + timestamps.minute.values / 60 + 5.5) % 24

    mean_temp = 25 - 8 * np.cos(2 * np.pi * (day_of_year - 15) / 365)
    temperature = mean_temp + 6 * np.sin(2 * np.pi * (local_hour - 9) / 24) + rng.normal(0, 0.7, n)
    humidity = np.clip(85 - 1.2 * (temperature - 20) + rng.normal(0, 4, n), 15, 100)
    pressure = 990 + 4 * np.sin(2 * np.pi * day_of_year / 365) + rng.normal(0, 1.0, n)
    wind_speed = np.clip(rng.gamma(2.0, 4.0, n), 0, 60)
    rainfall = np.where(rng.random(n) < 0.02, rng.exponential(3.0, n), 0.0)
    wind_direction = rng.uniform(0, 360, n)

    is_anomaly = rng.random(n) < anomaly_fraction
    sign = rng.choice([-1.0, 1.0], n)
    temperature = np.where(is_anomaly, temperature + sign * rng.uniform(12, 20, n), temperature)
    pressure = np.where(is_anomaly, pressure - sign * rng.uniform(12, 25, n), pressure)
    humidity = np.where(is_anomaly, np.clip(humidity + sign * 30, 0, 100), humidity)

    return pd.DataFrame({
        "timestamp": timestamps,
        "temperature": temperature.round(2),
        "humidity": humidity.round(2),
        "pressure": pressure.round(2),
        "rainfall": rainfall.round(2),
        "wind_speed": wind_speed.round(2),
        "wind_direction": wind_direction.round(1),
        "is_anomaly": is_anomaly,
    })


def preprocess_data(df):
    """Normalize timestamps and numeric sensor columns; handle missing values."""
    df = df.copy()
    if "timestamp" not in df.columns:
        raise ValueError("Training data must contain a timestamp column.")
    df["timestamp"] = _utc_naive(df["timestamp"])
    df = df.dropna(subset=["timestamp"]).drop_duplicates("timestamp")
    df = df.sort_values("timestamp").reset_index(drop=True)

    missing = [column for column in SENSOR_COLS if column not in df.columns]
    if missing:
        raise ValueError(f"Training data is missing columns: {', '.join(missing)}")

    for column in SENSOR_COLS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Circular interpolation for missing wind direction values.
    radians = np.deg2rad(df["wind_direction"])
    sin_values = pd.Series(np.sin(radians), index=df.index).interpolate(limit_direction="both")
    cos_values = pd.Series(np.cos(radians), index=df.index).interpolate(limit_direction="both")
    df["wind_direction"] = np.rad2deg(np.arctan2(sin_values, cos_values)) % 360

    other_columns = [c for c in SENSOR_COLS if c != "wind_direction"]
    df[other_columns] = df[other_columns].interpolate(limit_direction="both")
    return df.dropna(subset=SENSOR_COLS).reset_index(drop=True)


def _lagged_value(frame, source_column, hours, tolerance_minutes=30):
    """Find the most recent value at or before each timestamp minus N hours."""
    base = frame[["timestamp", source_column]].dropna().sort_values("timestamp")
    targets = pd.DataFrame({
        "target_time": frame["timestamp"] - pd.Timedelta(hours=hours),
        "_row_number": np.arange(len(frame)),
    }).sort_values("target_time")
    matched = pd.merge_asof(
        targets,
        base,
        left_on="target_time",
        right_on="timestamp",
        direction="backward",
        tolerance=pd.Timedelta(minutes=tolerance_minutes),
    ).sort_values("_row_number")
    return matched[source_column].reset_index(drop=True)


def _add_features(df):
    """Create time-aware features shared by training and live scoring."""
    out = df.copy()
    out["timestamp"] = _utc_naive(out["timestamp"])
    out = out.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    direction_radians = np.deg2rad(out["wind_direction"].astype(float))
    out["wind_direction_sin"] = np.sin(direction_radians)
    out["wind_direction_cos"] = np.cos(direction_radians)

    # Use timestamp-based lookbacks rather than assuming every row is 15 min apart.
    temp_1h = _lagged_value(out, "temperature", 1)
    humidity_1h = _lagged_value(out, "humidity", 1)
    pressure_3h = _lagged_value(out, "pressure", 3)
    out["temp_change_1h"] = out["temperature"].reset_index(drop=True) - temp_1h
    out["humidity_change_1h"] = out["humidity"].reset_index(drop=True) - humidity_1h
    out["pressure_change_3h"] = out["pressure"].reset_index(drop=True) - pressure_3h

    # A missing historical lookback is not treated as a giant change.
    out[["temp_change_1h", "humidity_change_1h", "pressure_change_3h"]] = (
        out[["temp_change_1h", "humidity_change_1h", "pressure_change_3h"]].fillna(0.0)
    )

    time_indexed = out.set_index("timestamp")
    out["temp_roll_mean_6h"] = (
        time_indexed["temperature"].rolling("6h", min_periods=1).mean().to_numpy()
    )
    out["pressure_roll_std_6h"] = (
        time_indexed["pressure"].rolling("6h", min_periods=2).std().fillna(0.0).to_numpy()
    )
    return out


def engineer_features(df):
    """Build the feature matrix used to train the detectors."""
    return _add_features(df).dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)


def build_manual_detectors(history):
    """Fit scaler, Isolation Forest, and novelty-mode LOF."""
    if len(history) < 30:
        raise ValueError("At least 30 feature rows are required to train the detectors.")

    X_raw = history[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    X_raw = X_raw.fillna(0.0).to_numpy(dtype=float)
    scaler = StandardScaler().fit(X_raw)
    X = scaler.transform(X_raw)

    iso = IsolationForest(
        n_estimators=200,
        contamination=0.02,
        random_state=42,
        n_jobs=-1,
    ).fit(X)

    neighbors = min(35, max(5, len(X) - 1))
    lof = LocalOutlierFactor(
        n_neighbors=neighbors,
        novelty=True,
        contamination=0.02,
    ).fit(X)
    return scaler, iso, lof


def make_manual_feature_row(history_df, temperature, humidity, pressure,
                             wind_speed, rainfall, wind_direction, timestamp=None):
    """Build one live feature row using the observation's real timestamp."""
    values = {
        "temperature": float(temperature),
        "humidity": float(humidity),
        "pressure": float(pressure),
        "wind_speed": float(wind_speed),
        "rainfall": float(rainfall),
        "wind_direction": float(wind_direction),
    }

    if timestamp is None:
        timestamp = pd.Timestamp.now(tz="UTC")
    parsed_timestamp = pd.to_datetime(timestamp, utc=True, errors="coerce")
    if pd.isna(parsed_timestamp):
        raise ValueError("timestamp must be a valid ISO date/time.")
    parsed_timestamp = parsed_timestamp.tz_convert(None)

    recent = history_df[["timestamp"] + SENSOR_COLS].copy()
    recent["timestamp"] = _utc_naive(recent["timestamp"])
    recent = recent.dropna(subset=["timestamp"]).sort_values("timestamp")
    # Keep enough rows for the 6-hour rolling window and 3-hour lookback.
    recent = recent.tail(100)

    new_row = pd.DataFrame([{"timestamp": parsed_timestamp, **values}])
    combined = pd.concat([recent, new_row], ignore_index=True)
    combined = combined.drop_duplicates("timestamp", keep="last").sort_values("timestamp")

    feature_frame = _add_features(combined)
    feature_row = feature_frame.tail(1).copy()

    out_of_range = [
        field for field, (low, high) in PHYSICAL_LIMITS.items()
        if not low <= values[field] <= high
    ]
    return feature_row, {
        "hard_issue": bool(out_of_range),
        "out_of_range": out_of_range,
    }


def update_history(history_df, observation):
    """Append an observation at its actual timestamp and keep history ordered."""
    timestamp = pd.to_datetime(
        observation.get("timestamp"), utc=True, errors="coerce"
    )
    if pd.isna(timestamp):
        timestamp = pd.Timestamp.now(tz="UTC")
    timestamp = timestamp.tz_convert(None)

    row = {
        "timestamp": timestamp,
        **{column: float(observation[column]) for column in SENSOR_COLS},
    }
    combined = pd.concat(
        [history_df[["timestamp"] + SENSOR_COLS], pd.DataFrame([row])],
        ignore_index=True,
    )
    combined["timestamp"] = _utc_naive(combined["timestamp"])
    combined = (
        combined.dropna(subset=["timestamp"])
        .drop_duplicates("timestamp", keep="last")
        .sort_values("timestamp")
    )
    return combined.tail(50000).reset_index(drop=True)
