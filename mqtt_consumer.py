
import os
import json
import requests
import paho.mqtt.client as mqtt

MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))

MQTT_TOPIC = os.getenv(
    "MQTT_TOPIC",
    "weather/station/+"
)

INGEST_URL = os.getenv(
    "FLASK_INGEST_URL",
    "http://127.0.0.1:5001/api/ingest"
)

MQTT_USERNAME = os.getenv("MQTT_USERNAME")
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD")


def on_connect(client, userdata, flags, rc, properties=None):

    if rc == 0:

        print("MQTT connected.")

        client.subscribe(MQTT_TOPIC, qos=1)

    else:

        print("MQTT connection failed:", rc)


def on_message(client, userdata, message):

    try:

        payload = json.loads(
            message.payload.decode("utf-8")
        )

        topic_parts = message.topic.split("/")

        station_id = (
            topic_parts[-1]
            if topic_parts
            else "unknown"
        )

        payload["station_id"] = payload.get(
            "station_id",
            station_id
        )

        payload["source"] = "mqtt"

        response = requests.post(
            INGEST_URL,
            json=payload,
            timeout=15
        )

        response.raise_for_status()

        print(
            "MQTT observation accepted:",
            payload["station_id"]
        )

    except Exception as exc:

        print("MQTT processing error:", exc)


def main():

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION1,
        client_id="aws-anomaly-consumer"
    )

    if MQTT_USERNAME:

        client.username_pw_set(
            MQTT_USERNAME,
            MQTT_PASSWORD or ""
        )

    client.on_connect = on_connect
    client.on_message = on_message

    client.connect(
        MQTT_HOST,
        MQTT_PORT,
        keepalive=60
    )

    print("Listening for physical sensor observations.")

    client.loop_forever()


if __name__ == "__main__":
    main()
