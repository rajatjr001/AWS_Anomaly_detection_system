"""Flask API for the weather-station anomaly detection dashboard."""

import os
import json
import logging
import queue
import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request, send_from_directory

import pipeline as pl
from database import init_db, save_reading, get_latest_readings, get_summary

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(BASE_DIR, "static"), static_url_path="")
logging.basicConfig(level=logging.INFO)

SENSOR_FIELDS = pl.SENSOR_COLS
PHYSICAL_LIMITS = pl.PHYSICAL_LIMITS
LATITUDE = float(os.getenv("WEATHER_LATITUDE", "29.6857"))
LONGITUDE = float(os.getenv("WEATHER_LONGITUDE", "76.9905"))
TRAIN_DAYS = 365
LOCK = threading.RLock()
SUBSCRIBERS = set()
SUB_LOCK = threading.Lock()


class ModelNotReady(RuntimeError):
    """Raised when a reading arrives before model training has completed."""


STATE = {
    "history": None,
    "scaler": None,
    "isolation_forest": None,
    "lof": None,
    "trained_at": None,
}


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def publish(event):
    """Publish a new-reading event to connected dashboard clients."""
    message = json.dumps(event, default=str)
    with SUB_LOCK:
        for subscriber_queue in list(SUBSCRIBERS):
            try:
                subscriber_queue.put_nowait(message)
            except queue.Full:
                # A slow browser can reconnect and reload the latest readings.
                pass


def load_training_history(n_days=TRAIN_DAYS):
    """Load cached Open-Meteo archive data, downloading it when absent."""
    data_dir = os.path.join(BASE_DIR, "data")
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, "training_history_real.csv")

    if os.path.exists(path):
        app.logger.info("Loading cached training history from %s", path)
        return pd.read_csv(path)

    try:
        raw = pl.fetch_openmeteo_history(LATITUDE, LONGITUDE, n_days=n_days)
        raw.to_csv(path, index=False)
        app.logger.info("Downloaded %s historical rows", len(raw))
        return raw
    except Exception:
        app.logger.exception("Open-Meteo archive download failed; using synthetic fallback data.")
        return pl.generate_synthetic_aws_data(n_days=n_days, anomaly_fraction=0.02)


def train_models(n_days=TRAIN_DAYS):
    """Prepare historical data and fit both anomaly detectors."""
    raw = pl.preprocess_data(load_training_history(n_days))
    feature_history = pl.engineer_features(raw)
    if len(feature_history) < 30:
        raise RuntimeError("Training history must contain at least 30 usable feature rows.")

    scaler, isolation_forest, lof = pl.build_manual_detectors(feature_history)

    with LOCK:
        # Keep raw sensor history; live features are built from the same raw columns.
        STATE.update(
            history=raw.reset_index(drop=True),
            scaler=scaler,
            isolation_forest=isolation_forest,
            lof=lof,
            trained_at=utc_now_iso(),
        )

    app.logger.info(
        "Models trained on %s historical feature rows (from %s sensor rows)",
        len(feature_history), len(raw)
    )
    return len(feature_history)


def score_observation(payload):
    """Validate and score one incoming sensor observation."""
    if STATE["history"] is None or STATE["scaler"] is None:
        raise ModelNotReady("The model is still training. Try again shortly.")

    values = {}
    for field in SENSOR_FIELDS:
        raw_value = payload.get(field, 0 if field == "rainfall" else None)
        if raw_value is None or raw_value == "":
            if field == "wind_direction":
                raw_value = float(STATE["history"]["wind_direction"].iloc[-1])
            else:
                raise ValueError(f"Missing required field: {field}")
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            raise ValueError(f"{field} must be numeric.")
        if not np.isfinite(value):
            raise ValueError(f"{field} must be a finite number.")
        values[field] = value

    timestamp = payload.get("timestamp") or utc_now_iso()
    parsed_timestamp = pd.to_datetime(timestamp, utc=True, errors="coerce")
    if pd.isna(parsed_timestamp):
        raise ValueError("timestamp must be a valid ISO date/time.")

    feature_row, quality_info = pl.make_manual_feature_row(
        STATE["history"],
        **values,
        timestamp=timestamp,
    )

    X_raw = feature_row[pl.FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X = STATE["scaler"].transform(X_raw.to_numpy(dtype=float))

    iso_prediction = int(STATE["isolation_forest"].predict(X)[0])
    iso_score = float(STATE["isolation_forest"].decision_function(X)[0])
    lof_prediction = int(STATE["lof"].predict(X)[0])
    lof_score = float(STATE["lof"].decision_function(X)[0])

    iso_anomaly = iso_prediction == -1
    lof_anomaly = lof_prediction == -1
    hard_issue = bool(quality_info["hard_issue"])

    if hard_issue or (iso_anomaly and lof_anomaly):
        status = "Anomalous/Requires Review"
    elif iso_anomaly or lof_anomaly:
        status = "Suspicious"
    else:
        status = "Normal/Good"

    return {
        **values,
        "timestamp": str(timestamp),
        "station_id": str(payload.get("station_id", "station-001")),
        "source": str(payload.get("source", "http")),
        "is_anomaly": bool(hard_issue or iso_anomaly or lof_anomaly),
        "anomaly_score": round(iso_score, 6),
        "status": status,
        "iso_forest_anomaly": iso_anomaly,
        "iso_forest_score": round(iso_score, 6),
        "lof_anomaly": lof_anomaly,
        "lof_score": round(lof_score, 6),
        "hard_quality_issue": hard_issue,
        "out_of_range": quality_info["out_of_range"],
    }


def _ingest(body):
    """Score, save, and publish one observation; ignore duplicate keys."""
    try:
        if not isinstance(body, dict):
            raise ValueError("Request body must be a JSON object.")

        with LOCK:
            result = score_observation(body)

            invalid_fields = [
                field
                for field, (low, high) in PHYSICAL_LIMITS.items()
                if not low <= result[field] <= high
            ]
            if invalid_fields:
                result.update(
                    hard_quality_issue=True,
                    status="Anomalous/Requires Review",
                    is_anomaly=True,
                    invalid_fields=invalid_fields,
                )

            reading_id = save_reading(result)
            if reading_id is None:
                return jsonify({
                    "ok": True,
                    "duplicate": True,
                    "message": "Reading already exists. Duplicate ignored.",
                    "observation": result,
                }), 200

            # Only genuinely new readings enter rolling feature history.
            STATE["history"] = pl.update_history(STATE["history"], result)

        publish({
            "timestamp": result["timestamp"],
            "source": result["source"],
            "temperature": result["temperature"],
            "status": result["status"],
        })
        return jsonify({"ok": True, "duplicate": False, "observation": result}), 201

    except ModelNotReady as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503
    except (TypeError, ValueError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception:
        app.logger.exception("Ingestion failed")
        return jsonify({"ok": False, "error": "Processing failed. Check server logs."}), 500


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/health")
def health():
    return jsonify({
        "ok": True,
        "trained": STATE["history"] is not None,
        "trained_at": STATE["trained_at"],
        "database": "connected",
    })


@app.post("/api/train")
def train():
    body = request.get_json(silent=True) or {}
    try:
        n_days = max(3, min(int(body.get("n_days", TRAIN_DAYS)), 730))
        count = train_models(n_days=n_days)
        return jsonify({"ok": True, "training_rows": count, "trained_at": STATE["trained_at"]})
    except (TypeError, ValueError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception:
        app.logger.exception("Manual training failed")
        return jsonify({"ok": False, "error": "Training failed. Check server logs."}), 500


@app.post("/api/ingest")
def ingest():
    return _ingest(request.get_json(silent=True) or {})


@app.post("/api/manual")
def manual():
    body = request.get_json(silent=True) or {}
    if isinstance(body, dict):
        body["source"] = "manual"
    return _ingest(body)


@app.get("/api/readings/latest")
def readings_latest():
    limit = request.args.get("limit", default=100, type=int)
    limit = max(1, min(limit or 100, 1000))
    return jsonify({"ok": True, "readings": get_latest_readings(limit)})


@app.get("/api/summary")
def summary():
    return jsonify({"ok": True, **get_summary()})


@app.get("/api/timeseries")
def timeseries():
    variable = request.args.get("variable", "temperature")
    if variable not in set(SENSOR_FIELDS):
        return jsonify({"ok": False, "error": "Unsupported variable"}), 400
    rows = get_latest_readings(500)
    return jsonify({
        "ok": True,
        "variable": variable,
        "points": [
            {
                "timestamp": row["timestamp"],
                variable: row[variable],
                "is_anomaly": row["is_anomaly"],
                "status": row["status"],
            }
            for row in rows
        ],
    })


@app.get("/api/stream")
def stream():
    """Server-Sent Events endpoint for dashboard updates."""
    subscriber_queue = queue.Queue(maxsize=100)

    def events():
        with SUB_LOCK:
            SUBSCRIBERS.add(subscriber_queue)
        try:
            yield "retry: 3000\n\n"
            while True:
                try:
                    message = subscriber_queue.get(timeout=20)
                    yield f"event: reading\ndata: {message}\n\n"
                except queue.Empty:
                    yield ": keep-alive\n\n"
        finally:
            with SUB_LOCK:
                SUBSCRIBERS.discard(subscriber_queue)

    return Response(
        events(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Initialize database and start model training in the background.
init_db()


def background_train():
    try:
        train_models()
    except Exception:
        app.logger.exception("Model training failed; check the data source and call POST /api/train.")


threading.Thread(target=background_train, daemon=True).start()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5002")), debug=False)
