"""Real-time IoT Telemetry Streaming Simulator for Sentinel-ML.

Streams timestamped sensor readings over HTTP to POST /api/v1/predict at a configurable
cadence. Serves both as a live demo tool and as a minimal reference template for
ESP32, Raspberry Pi, PLC gateways, or edge telemetry collectors.

Examples:
    # Stream 30 normal + drifting readings for PUMP-01 every 0.5 seconds
    python scripts/stream_simulator.py --asset PUMP-01 --scenario drift --count 30 --interval 0.5

    # Replay rows from a generated CSV file
    python scripts/stream_simulator.py --asset COLDROOM-01 --csv data/synthetic/coldroom_01_labeled.csv --count 50
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd


ASSET_BASELINES: dict[str, dict[str, tuple[float, float]]] = {
    "PUMP-01": {
        "temperature": (54.0, 0.6),
        "vibration_rms": (2.1, 0.12),
        "pressure": (4.8, 0.08),
    },
    "COLDROOM-01": {
        "temperature": (2.0, 0.25),
        "humidity": (78.0, 1.0),
        "compressor_current": (11.5, 0.35),
    },
    "SERVER-01": {
        "cpu_temp": (54.0, 1.0),
        "cpu_load": (35.0, 3.5),
        "fan_rpm": (2150.0, 45.0),
    },
}


def _generate_live_reading(
    asset_code: str,
    step: int,
    total_steps: int,
    scenario: str,
    rng: np.random.Generator,
) -> dict[str, float]:
    base = ASSET_BASELINES.get(asset_code)
    if base is None:
        raise ValueError(f"Unsupported built-in asset '{asset_code}'. Use --csv for custom assets.")

    readings = {k: float(mean + rng.normal(0.0, std)) for k, (mean, std) in base.items()}

    if scenario == "drift" and step >= total_steps // 3:
        progress = (step - total_steps // 3) / max(total_steps - total_steps // 3, 1)
        if asset_code == "PUMP-01":
            readings["vibration_rms"] += 3.2 * progress
            readings["temperature"] += 14.0 * progress
            readings["pressure"] -= 0.6 * progress
        elif asset_code == "COLDROOM-01":
            readings["temperature"] += 4.5 * progress
            readings["humidity"] += 10.0 * progress
            readings["compressor_current"] += 5.0 * progress
        elif asset_code == "SERVER-01":
            readings["cpu_temp"] += 22.0 * progress
            readings["fan_rpm"] -= 800.0 * progress
    elif scenario == "fault" and step == total_steps - 1:
        first_sensor = next(iter(readings))
        readings[first_sensor] = -999.0  # Simulated broken sensor / open loop

    return {k: round(v, 3) for k, v in readings.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream live sensor telemetry to Sentinel-ML API.")
    parser.add_argument("--api-url", default="http://localhost:8000", help="Sentinel-ML FastAPI base URL.")
    parser.add_argument("--asset", default="PUMP-01", help="Target asset code (e.g. PUMP-01).")
    parser.add_argument(
        "--scenario",
        choices=["normal", "drift", "fault"],
        default="drift",
        help="Synthetic live scenario when --csv is not provided (default: drift).",
    )
    parser.add_argument("--csv", type=Path, default=None, help="Optional CSV file to replay.")
    parser.add_argument("--start-row", type=int, default=0, help="Starting row index when replaying a CSV.")
    parser.add_argument("--count", type=int, default=25, help="Number of readings to stream.")
    parser.add_argument("--interval", type=float, default=0.5, help="Delay in seconds between HTTP requests.")
    parser.add_argument("--step-minutes", type=int, default=5, help="Simulated timestamp increment in minutes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    base_url = args.api_url.rstrip("/")

    csv_df: pd.DataFrame | None = None
    sensor_cols: list[str] = []
    if args.csv is not None:
        csv_df = pd.read_csv(args.csv)
        sensor_cols = [c for c in csv_df.columns if c not in ("timestamp", "true_label")]

    start_ts = datetime.now(timezone.utc)
    print(f"Streaming {args.count} readings for {args.asset} -> {base_url}/api/v1/predict ...")

    with httpx.Client(base_url=base_url, timeout=30.0) as client:
        for i in range(args.count):
            if csv_df is not None:
                row_idx = args.start_row + i
                if row_idx >= len(csv_df):
                    break
                row = csv_df.iloc[row_idx]
                ts_str = str(row["timestamp"])
                readings: dict[str, Any] = {c: (None if pd.isna(row[c]) else float(row[c])) for c in sensor_cols}
            else:
                ts_str = (start_ts + timedelta(minutes=i * args.step_minutes)).isoformat()
                readings = _generate_live_reading(args.asset, i, args.count, args.scenario, rng)

            payload = {
                "asset_code": args.asset,
                "timestamp": ts_str,
                "readings": readings,
                "persist": True,
            }
            resp = client.post("/api/v1/predict", json=payload)
            resp.raise_for_status()
            data = resp.json()

            top_driver = (
                f"{data['root_causes'][0]['sensor']} ({data['root_causes'][0]['contribution_pct']}%)"
                if data.get("root_causes")
                else "-"
            )
            print(
                f"[{i + 1:03d}/{args.count}] {data['status']:<13} | "
                f"score={data['anomaly_score']:.3f} | sev={str(data['severity']):<6} | "
                f"driver={top_driver} | {data['message']}"
            )
            if i < args.count - 1 and args.interval > 0:
                time.sleep(args.interval)

    print("Streaming complete.")


if __name__ == "__main__":
    main()
