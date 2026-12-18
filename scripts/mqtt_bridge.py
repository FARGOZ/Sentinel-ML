"""Lightweight MQTT-to-Sentinel-ML Bridge for ESP32, Raspberry Pi, PLC gateways, and Home Assistant.

Requires optional dependency:
    pip install paho-mqtt

Subscribes to an MQTT topic (default: `sentinel/+/telemetry`), parses JSON sensor readings,
and forwards them to Sentinel-ML `POST /api/v1/predict`.

Example MQTT message on topic `sentinel/PUMP-01/telemetry`:
    {"temperature": 56.2, "vibration_rms": 2.3, "pressure": 4.75}
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from typing import Any

import httpx


def parse_mqtt_message(topic: str, payload_bytes: bytes) -> dict[str, Any]:
    """Convert an incoming MQTT topic + JSON payload into a Sentinel-ML /predict request body."""
    try:
        data = json.loads(payload_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid UTF-8 JSON payload on topic '{topic}': {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object payload on topic '{topic}'")

    # Resolve asset_code from payload or second segment of `sentinel/<ASSET_CODE>/telemetry`
    asset_code = data.get("asset_code")
    if not asset_code:
        parts = [p for p in topic.split("/") if p]
        if len(parts) >= 2:
            asset_code = parts[1]
        else:
            raise ValueError(f"Could not infer asset_code from topic '{topic}' or payload.")

    timestamp = data.get("timestamp") or datetime.now(timezone.utc).isoformat()

    if isinstance(data.get("readings"), dict):
        readings = data["readings"]
    else:
        meta = {"asset_code", "timestamp", "persist"}
        readings = {k: v for k, v in data.items() if k not in meta}

    if not readings:
        raise ValueError(f"No sensor readings found in MQTT payload on topic '{topic}'.")

    return {
        "asset_code": str(asset_code),
        "timestamp": str(timestamp),
        "readings": readings,
        "persist": bool(data.get("persist", True)),
    }


def main() -> None:
    try:
        import paho.mqtt.client as mqtt  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit("paho-mqtt is required for the MQTT bridge. Install it with: pip install paho-mqtt") from exc

    parser = argparse.ArgumentParser(description="Bridge MQTT sensor telemetry to Sentinel-ML FastAPI.")
    parser.add_argument("--broker", default=os.getenv("MQTT_BROKER", "localhost"), help="MQTT broker host.")
    parser.add_argument("--port", type=int, default=int(os.getenv("MQTT_PORT", "1883")), help="MQTT broker port.")
    parser.add_argument("--topic", default=os.getenv("MQTT_TOPIC", "sentinel/+/telemetry"), help="MQTT topic filter.")
    parser.add_argument("--username", default=os.getenv("MQTT_USERNAME"), help="Optional MQTT username.")
    parser.add_argument("--password", default=os.getenv("MQTT_PASSWORD"), help="Optional MQTT password.")
    parser.add_argument("--api-url", default=os.getenv("API_BASE_URL", "http://localhost:8000"), help="Sentinel-ML API URL.")
    parser.add_argument("--api-key", default=os.getenv("API_KEY", ""), help="Optional X-API-Key header.")
    args = parser.parse_args()

    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    http_client = httpx.Client(base_url=args.api_url.rstrip("/"), headers=headers, timeout=15.0)

    def on_connect(client: Any, _userdata: Any, _flags: Any, reason_code: Any, _props: Any = None) -> None:
        print(f"Connected to MQTT broker {args.broker}:{args.port} (code={reason_code}). Subscribing to '{args.topic}'...")
        client.subscribe(args.topic)

    def on_message(_client: Any, _userdata: Any, msg: Any) -> None:
        try:
            body = parse_mqtt_message(msg.topic, msg.payload)
            resp = http_client.post("/api/v1/predict", json=body)
            resp.raise_for_status()
            res = resp.json()
            print(
                f"[MQTT -> {body['asset_code']}] {res['status']} | "
                f"score={res['anomaly_score']:.3f} | sev={res['severity']} | {res['message']}"
            )
        except Exception as exc:
            print(f"[MQTT ERROR] topic={msg.topic}: {exc}")

    mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    if args.username:
        mqtt_client.username_pw_set(args.username, args.password)
    mqtt_client.on_connect = on_connect
    mqtt_client.on_message = on_message
    mqtt_client.connect(args.broker, args.port, keepalive=60)

    try:
        mqtt_client.loop_forever()
    except KeyboardInterrupt:
        print("Shutting down MQTT bridge...")
    finally:
        http_client.close()


if __name__ == "__main__":
    main()
