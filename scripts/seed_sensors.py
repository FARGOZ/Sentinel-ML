"""Realistic synthetic telemetry generator for Sentinel-ML.

Generates reproducible time-series CSV datasets featuring:
- Diurnal ambient/load cycles with correlated multivariate sensor dynamics
- Planned equipment shutdown (IDLE) and startup transient periods (non-faults)
- Gradual multivariate degradation drift (e.g. bearing wear / seal failure)
- Transient hydraulic/load spikes
- Optional instrumentation faults (out-of-range & flatline) for Layer 1 testing
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def generate_pump_dataset(
    days: int = 14,
    interval_minutes: int = 5,
    seed: int = 42,
    include_sensor_faults: bool = True,
) -> pd.DataFrame:
    """Generate synthetic telemetry for PUMP-01 (temperature, vibration_rms, pressure)."""
    rng = np.random.default_rng(seed)
    n_points = int((days * 24 * 60) / interval_minutes)
    start_time = datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)
    timestamps = [start_time + timedelta(minutes=i * interval_minutes) for i in range(n_points)]

    t_hours = np.arange(n_points) * (interval_minutes / 60.0)
    diurnal = np.sin(2 * np.pi * t_hours / 24.0)
    load_cycle = 0.5 * np.sin(2 * np.pi * t_hours / 72.0)

    # Baseline healthy operating curves (correlated process variables)
    pressure = 4.8 + 0.15 * load_cycle + rng.normal(0.0, 0.08, n_points)
    temperature = 54.0 + 3.0 * diurnal + 1.5 * load_cycle + rng.normal(0.0, 0.6, n_points)
    vibration = 2.1 + 0.12 * load_cycle + rng.normal(0.0, 0.12, n_points)
    true_label = np.zeros(n_points, dtype=int)

    # 1. Planned shutdown (IDLE) + startup transient periods (NOT faults -> label 0)
    steps_per_day = int((24 * 60) / interval_minutes)
    shutdown_starts = [int(3.2 * steps_per_day), int(8.5 * steps_per_day)]
    shutdown_len = int(4 * 60 / interval_minutes)  # 4 hours off
    startup_len = int(15 / interval_minutes)       # 15 min startup transient

    for start_idx in shutdown_starts:
        end_idx = min(start_idx + shutdown_len, n_points)
        if start_idx >= n_points:
            continue
        # Equipment off: zero discharge pressure, near-zero vibration, cools toward ambient 24 C
        pressure[start_idx:end_idx] = rng.uniform(0.0, 0.05, end_idx - start_idx)
        vibration[start_idx:end_idx] = rng.uniform(0.02, 0.08, end_idx - start_idx)
        cool_curve = np.linspace(temperature[start_idx], 24.0, end_idx - start_idx)
        temperature[start_idx:end_idx] = cool_curve + rng.normal(0.0, 0.2, end_idx - start_idx)

        # Startup transient right after restart (elevated vibration & pressure ramp)
        ramp_end = min(end_idx + startup_len, n_points)
        if ramp_end > end_idx:
            ramp_len = ramp_end - end_idx
            pressure[end_idx:ramp_end] = np.linspace(1.8, 5.2, ramp_len) + rng.normal(0.0, 0.1, ramp_len)
            vibration[end_idx:ramp_end] = np.linspace(3.8, 2.3, ramp_len) + rng.normal(0.0, 0.15, ramp_len)
            temperature[end_idx:ramp_end] = np.linspace(30.0, 52.0, ramp_len) + rng.normal(0.0, 0.4, ramp_len)

    # 2. Multivariate gradual degradation drift (bearing/seal wear) -> label 1
    # Placed in the final third of the dataset so temporal train/test splits see it cleanly
    drift_start = int(10.5 * steps_per_day)
    drift_len = int(8 * 60 / interval_minutes)  # 8 hours progressive drift
    drift_end = min(drift_start + drift_len, n_points)
    if drift_start < n_points:
        ramp = np.linspace(0.0, 1.0, drift_end - drift_start)
        vibration[drift_start:drift_end] += 4.6 * (ramp ** 1.3)
        temperature[drift_start:drift_end] += 20.0 * (ramp ** 1.2)
        pressure[drift_start:drift_end] -= 0.75 * ramp
        true_label[drift_start:drift_end] = 1

    # 3. Second shorter drift / cavitation episode -> label 1
    cav_start = int(12.2 * steps_per_day)
    cav_len = int(2 * 60 / interval_minutes)  # 2 hours
    cav_end = min(cav_start + cav_len, n_points)
    if cav_start < n_points:
        vibration[cav_start:cav_end] += rng.uniform(2.2, 3.4, cav_end - cav_start)
        pressure[cav_start:cav_end] -= rng.uniform(0.9, 1.4, cav_end - cav_start)
        temperature[cav_start:cav_end] += rng.uniform(6.0, 10.0, cav_end - cav_start)
        true_label[cav_start:cav_end] = 1

    # 4. Subtle early anomaly in the first half (so supervised splits have positives if needed)
    early_start = int(5.4 * steps_per_day)
    early_len = int(1.5 * 60 / interval_minutes)
    early_end = min(early_start + early_len, n_points)
    if early_start < n_points:
        ramp = np.linspace(0.2, 1.0, early_end - early_start)
        vibration[early_start:early_end] += 2.8 * ramp
        temperature[early_start:early_end] += 11.0 * ramp
        pressure[early_start:early_end] -= 0.55 * ramp
        true_label[early_start:early_end] = 1

    # 5. Optional instrumentation faults (Layer 1: flatline + out-of-range)
    if include_sensor_faults:
        flat_start = int(13.0 * steps_per_day)
        flat_end = min(flat_start + 15, n_points)
        if flat_start < n_points:
            temperature[flat_start:flat_end] = 55.25  # Frozen PLC/sensor value
            true_label[flat_start:flat_end] = 1

        oor_idx = int(13.5 * steps_per_day)
        if oor_idx < n_points:
            temperature[oor_idx] = -99.0  # Open thermocouple / broken 4-20 mA loop
            true_label[oor_idx] = 1

    df = pd.DataFrame(
        {
            "timestamp": [ts.isoformat() for ts in timestamps],
            "temperature": np.round(temperature, 3),
            "vibration_rms": np.round(np.clip(vibration, 0.0, None), 3),
            "pressure": np.round(np.clip(pressure, 0.0, None), 3),
            "true_label": true_label,
        }
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic sensor telemetry CSVs for Sentinel-ML.")
    parser.add_argument("--days", type=int, default=14, help="Number of days to simulate (default: 14).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/synthetic"),
        help="Directory to write generated CSV datasets.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = generate_pump_dataset(days=args.days, seed=args.seed, include_sensor_faults=True)

    labeled_path = args.output_dir / "pump_01_labeled.csv"
    df.to_csv(labeled_path, index=False)

    # First 9 days as predominantly healthy unlabeled training dataset for Isolation Forest
    split_idx = int(len(df) * 0.65)
    train_unlabeled = df.iloc[:split_idx].drop(columns=["true_label"])
    train_path = args.output_dir / "pump_01_train.csv"
    train_unlabeled.to_csv(train_path, index=False)

    anomaly_count = int(df["true_label"].sum())
    print(f"Generated {len(df)} rows ({anomaly_count} labeled anomalies).")
    print(f"  - Labeled dataset:   {labeled_path}")
    print(f"  - Unlabeled train:   {train_path} ({len(train_unlabeled)} rows)")


if __name__ == "__main__":
    main()
