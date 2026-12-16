
"""
Poll Open-Meteo and send new readings to the Flask app.

Open-Meteo updates its current weather values approximately
every 15 minutes.

The collector checks every 60 seconds by default but sends
only when a new timestamp is available.
"""

import os
import time
import requests


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

FLASK_INGEST_URL = os.getenv(
    "FLASK_INGEST_URL",
    "http://127.0.0.1:5001/api/ingest"
)

LATITUDE = float(
    os.getenv("WEATHER_LATITUDE", "29.6857")
)

LONGITUDE = float(
    os.getenv("WEATHER_LONGITUDE", "76.9905")
)

POLL_SECONDS = max(
    30,
    int(os.getenv("POLL_SECONDS", "60"))
)

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

CURRENT_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m"
]

STATION_ID = "open-meteo-karnal"


# --------------------------------------------------
# FETCH WEATHER DATA
# --------------------------------------------------

def fetch_weather():

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "current": ",".join(CURRENT_VARS),
        "timezone": "UTC"
    }

    response = requests.get(
        WEATHER_URL,
        params=params,
        timeout=20
    )

    response.raise_for_status()

    current = response.json()["current"]

    observation = {
        "timestamp": current["time"],

        "station_id": STATION_ID,

        "source": "open-meteo",

        "temperature": current["temperature_2m"],

        "humidity": current["relative_humidity_2m"],

        "pressure": current["surface_pressure"],

        "rainfall": current["precipitation"],

        "wind_speed": current["wind_speed_10m"],

        "wind_direction": current["wind_direction_10m"]
    }

    return observation


# --------------------------------------------------
# SEND DATA TO FLASK
# --------------------------------------------------

def send_to_flask(observation):

    response = requests.post(
        FLASK_INGEST_URL,
        json=observation,
        timeout=20
    )

    response.raise_for_status()

    result = response.json()

    if result.get("duplicate"):

        print(
            "Duplicate ignored:",
            observation["timestamp"]
        )

        return

    saved = result["observation"]

    print(
        "Stored:",
        saved["timestamp"],
        saved["status"],
        saved["temperature"],
        "C"
    )


# --------------------------------------------------
# MAIN COLLECTOR
# --------------------------------------------------

def main():

    print("=" * 55)

    print("WEATHER DATA COLLECTOR STARTED")

    print("Station:", STATION_ID)

    print("Polling interval:", POLL_SECONDS, "seconds")

    print("Flask endpoint:", FLASK_INGEST_URL)

    print("Press Ctrl+C to stop.")

    print("=" * 55)

    last_timestamp = None

    try:

        while True:

            try:

                # Fetch latest weather observation.
                observation = fetch_weather()

                current_timestamp = observation["timestamp"]

                # Check if Open-Meteo has a new reading.
                if current_timestamp == last_timestamp:

                    print(
                        "No new reading yet:",
                        current_timestamp
                    )

                else:

                    # Send new observation to Flask.
                    send_to_flask(observation)

                    last_timestamp = current_timestamp

            except requests.ConnectionError:

                print(
                    "Cannot reach Flask application.",
                    "Is app.py running?"
                )

            except requests.HTTPError as exc:

                print(
                    "HTTP error:",
                    exc
                )

            except requests.RequestException as exc:

                print(
                    "Request error:",
                    exc
                )

            except (KeyError, ValueError, TypeError) as exc:

                print(
                    "Invalid weather response:",
                    exc
                )

            except Exception as exc:

                print(
                    "Unexpected collector error:",
                    exc
                )

            # Wait before the next polling request.
            time.sleep(POLL_SECONDS)

    except KeyboardInterrupt:

        print("\nCollector stopped by user.")

    finally:

        print("Weather collector closed.")


# --------------------------------------------------
# RUN COLLECTOR
# --------------------------------------------------

if __name__ == "__main__":

    main()
