"""Realistic multi-asset synthetic telemetry generator for Sentinel-ML.

Generates reproducible time-series CSV datasets for all 3 bundled YAML templates:
- PUMP-01: Centrifugal water pump (temperature, vibration_rms, pressure)
- COLDROOM-01: Cold storage room (temperature, humidity, compressor_current)
- SERVER-01: Compute / homelab server (cpu_temp, cpu_load, fan_rpm)

Each generator simulates realistic operating dynamics:
- Normal diurnal/load cycles with correlated multivariate sensors
- Planned idle/off cycles and startup transients (labeled 0, non-faults)
- Gradual multivariate degradation drift (labeled 1)
- Transient fault spikes (labeled 1)
- Optional instrumentation faults (flatline & out-of-range) for Layer 1 testing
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

    pressure = 4.8 + 0.15 * load_cycle + rng.normal(0.0, 0.08, n_points)
    temperature = 54.0 + 3.0 * diurnal + 1.5 * load_cycle + rng.normal(0.0, 0.6, n_points)
    vibration = 2.1 + 0.12 * load_cycle + rng.normal(0.0, 0.12, n_points)
    true_label = np.zeros(n_points, dtype=int)

    steps_per_day = int((24 * 60) / interval_minutes)
    shutdown_starts = [int(3.2 * steps_per_day), int(8.5 * steps_per_day)]
    shutdown_len = int(4 * 60 / interval_minutes)
    startup_len = int(15 / interval_minutes)

    for start_idx in shutdown_starts:
        end_idx = min(start_idx + shutdown_len, n_points)
        if start_idx >= n_points:
            continue
        pressure[start_idx:end_idx] = rng.uniform(0.0, 0.05, end_idx - start_idx)
        vibration[start_idx:end_idx] = rng.uniform(0.02, 0.08, end_idx - start_idx)
        cool_curve = np.linspace(temperature[start_idx], 24.0, end_idx - start_idx)
        temperature[start_idx:end_idx] = cool_curve + rng.normal(0.0, 0.2, end_idx - start_idx)

        ramp_end = min(end_idx + startup_len, n_points)
        if ramp_end > end_idx:
            ramp_len = ramp_end - end_idx
            pressure[end_idx:ramp_end] = np.linspace(1.8, 5.2, ramp_len) + rng.normal(0.0, 0.1, ramp_len)
            vibration[end_idx:ramp_end] = np.linspace(3.8, 2.3, ramp_len) + rng.normal(0.0, 0.15, ramp_len)
            temperature[end_idx:ramp_end] = np.linspace(30.0, 52.0, ramp_len) + rng.normal(0.0, 0.4, ramp_len)

    # Gradual bearing/seal degradation drift
    drift_start = int(10.5 * steps_per_day)
    drift_end = min(drift_start + int(8 * 60 / interval_minutes), n_points)
    if drift_start < n_points:
        ramp = np.linspace(0.0, 1.0, drift_end - drift_start)
        vibration[drift_start:drift_end] += 4.6 * (ramp ** 1.3)
        temperature[drift_start:drift_end] += 20.0 * (ramp ** 1.2)
        pressure[drift_start:drift_end] -= 0.75 * ramp
        true_label[drift_start:drift_end] = 1

    # Cavitation episode
    cav_start = int(12.2 * steps_per_day)
    cav_end = min(cav_start + int(2 * 60 / interval_minutes), n_points)
    if cav_start < n_points:
        vibration[cav_start:cav_end] += rng.uniform(2.2, 3.4, cav_end - cav_start)
        pressure[cav_start:cav_end] -= rng.uniform(0.9, 1.4, cav_end - cav_start)
        temperature[cav_start:cav_end] += rng.uniform(6.0, 10.0, cav_end - cav_start)
        true_label[cav_start:cav_end] = 1

    # Early fault so chronological supervised splits have positives in training partition
    early_start = int(5.4 * steps_per_day)
    early_end = min(early_start + int(1.5 * 60 / interval_minutes), n_points)
    if early_start < n_points:
        ramp = np.linspace(0.2, 1.0, early_end - early_start)
        vibration[early_start:early_end] += 2.8 * ramp
        temperature[early_start:early_end] += 11.0 * ramp
        pressure[early_start:early_end] -= 0.55 * ramp
        true_label[early_start:early_end] = 1

    if include_sensor_faults:
        flat_start = int(13.0 * steps_per_day)
        flat_end = min(flat_start + 15, n_points)
        if flat_start < n_points:
            temperature[flat_start:flat_end] = 55.25
            true_label[flat_start:flat_end] = 1

        oor_idx = int(13.5 * steps_per_day)
        if oor_idx < n_points:
            temperature[oor_idx] = -99.0
            true_label[oor_idx] = 1

    return pd.DataFrame(
        {
            "timestamp": [ts.isoformat() for ts in timestamps],
            "temperature": np.round(temperature, 3),
            "vibration_rms": np.round(np.clip(vibration, 0.0, None), 3),
            "pressure": np.round(np.clip(pressure, 0.0, None), 3),
            "true_label": true_label,
        }
    )


def generate_cold_room_dataset(
    days: int = 14,
    interval_minutes: int = 5,
    seed: int = 101,
    include_sensor_faults: bool = True,
) -> pd.DataFrame:
    """Generate synthetic telemetry for COLDROOM-01 (temperature, humidity, compressor_current)."""
    rng = np.random.default_rng(seed)
    n_points = int((days * 24 * 60) / interval_minutes)
    start_time = datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)
    timestamps = [start_time + timedelta(minutes=i * interval_minutes) for i in range(n_points)]

    t_hours = np.arange(n_points) * (interval_minutes / 60.0)
    diurnal = np.sin(2 * np.pi * t_hours / 24.0)

    # Normal refrigerated storage around 2.0 C, 78% RH, compressor running at ~11.5 A
    temperature = 2.0 + 0.6 * diurnal + rng.normal(0.0, 0.25, n_points)
    humidity = 78.0 + 2.5 * diurnal + rng.normal(0.0, 1.0, n_points)
    compressor_current = 11.5 + 0.8 * diurnal + rng.normal(0.0, 0.35, n_points)
    true_label = np.zeros(n_points, dtype=int)

    steps_per_day = int((24 * 60) / interval_minutes)

    # Planned defrost / compressor off cycles (IDLE, label 0)
    for day_mark in [2.5, 6.5, 9.5]:
        s_idx = int(day_mark * steps_per_day)
        e_idx = min(s_idx + int(45 / interval_minutes), n_points)
        if s_idx < n_points:
            compressor_current[s_idx:e_idx] = rng.uniform(0.1, 0.35, e_idx - s_idx)
            temperature[s_idx:e_idx] += np.linspace(0.0, 1.4, e_idx - s_idx)

    # Fault 1 (early): Door left slightly ajar -> temperature & humidity climb while compressor strains
    f1_start = int(4.8 * steps_per_day)
    f1_end = min(f1_start + int(2 * 60 / interval_minutes), n_points)
    if f1_start < n_points:
        ramp = np.linspace(0.2, 1.0, f1_end - f1_start)
        temperature[f1_start:f1_end] += 4.5 * ramp
        humidity[f1_start:f1_end] += 13.0 * ramp
        compressor_current[f1_start:f1_end] += 4.8 * ramp
        true_label[f1_start:f1_end] = 1

    # Fault 2 (late): Slow refrigerant leak / condenser fouling -> progressive temp rise + high current
    f2_start = int(11.0 * steps_per_day)
    f2_end = min(f2_start + int(7 * 60 / interval_minutes), n_points)
    if f2_start < n_points:
        ramp = np.linspace(0.0, 1.0, f2_end - f2_start)
        temperature[f2_start:f2_end] += 5.5 * (ramp ** 1.2)
        humidity[f2_start:f2_end] += 11.0 * ramp
        compressor_current[f2_start:f2_end] += 6.2 * (ramp ** 1.1)
        true_label[f2_start:f2_end] = 1

    if include_sensor_faults:
        flat_start = int(13.2 * steps_per_day)
        flat_end = min(flat_start + 18, n_points)
        if flat_start < n_points:
            humidity[flat_start:flat_end] = 77.5
            true_label[flat_start:flat_end] = 1

        oor_idx = int(13.6 * steps_per_day)
        if oor_idx < n_points:
            temperature[oor_idx] = 85.0  # Outside [-40, 50] C physical range
            true_label[oor_idx] = 1

    return pd.DataFrame(
        {
            "timestamp": [ts.isoformat() for ts in timestamps],
            "temperature": np.round(temperature, 3),
            "humidity": np.round(np.clip(humidity, 0.0, 100.0), 3),
            "compressor_current": np.round(np.clip(compressor_current, 0.0, None), 3),
            "true_label": true_label,
        }
    )


def generate_server_dataset(
    days: int = 3,
    interval_minutes: int = 1,
    seed: int = 202,
    include_sensor_faults: bool = True,
) -> pd.DataFrame:
    """Generate synthetic telemetry for SERVER-01 (cpu_temp, cpu_load, fan_rpm)."""
    rng = np.random.default_rng(seed)
    n_points = int((days * 24 * 60) / interval_minutes)
    start_time = datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)
    timestamps = [start_time + timedelta(minutes=i * interval_minutes) for i in range(n_points)]

    t_hours = np.arange(n_points) * (interval_minutes / 60.0)
    workload = 35.0 + 20.0 * np.sin(2 * np.pi * t_hours / 24.0) + rng.normal(0.0, 4.0, n_points)
    cpu_load = np.clip(workload, 5.0, 88.0)
    # Healthy thermal coupling: CPU temp and fan RPM track CPU load smoothly
    cpu_temp = 42.0 + 0.35 * cpu_load + rng.normal(0.0, 1.0, n_points)
    fan_rpm = 1400.0 + 22.0 * cpu_load + rng.normal(0.0, 45.0, n_points)
    true_label = np.zeros(n_points, dtype=int)

    steps_per_day = int((24 * 60) / interval_minutes)

    # Planned reboot / maintenance window (IDLE, label 0)
    off_start = int(0.9 * steps_per_day)
    off_end = min(off_start + 15, n_points)
    if off_start < n_points:
        fan_rpm[off_start:off_end] = 0.0
        cpu_load[off_start:off_end] = 0.0
        cpu_temp[off_start:off_end] = 28.0

    # Fault 1 (early): Cooling fan degradation -> fan RPM drops while CPU temp rises under moderate load
    f1_start = int(1.3 * steps_per_day)
    f1_end = min(f1_start + 60, n_points)
    if f1_start < n_points:
        ramp = np.linspace(0.2, 1.0, f1_end - f1_start)
        fan_rpm[f1_start:f1_end] -= 900.0 * ramp
        cpu_temp[f1_start:f1_end] += 22.0 * ramp
        true_label[f1_start:f1_end] = 1

    # Fault 2 (late): Thermal paste / airflow blockage -> gradual temp climb with fan maxing out
    f2_start = int(2.4 * steps_per_day)
    f2_end = min(f2_start + 120, n_points)
    if f2_start < n_points:
        ramp = np.linspace(0.0, 1.0, f2_end - f2_start)
        cpu_temp[f2_start:f2_end] += 28.0 * (ramp ** 1.15)
        fan_rpm[f2_start:f2_end] += 1800.0 * ramp
        true_label[f2_start:f2_end] = 1

    if include_sensor_faults:
        oor_idx = int(2.85 * steps_per_day)
        if oor_idx < n_points:
            cpu_temp[oor_idx] = 155.0  # Outside [0, 120] C physical range
            true_label[oor_idx] = 1

    return pd.DataFrame(
        {
            "timestamp": [ts.isoformat() for ts in timestamps],
            "cpu_temp": np.round(cpu_temp, 3),
            "cpu_load": np.round(np.clip(cpu_load, 0.0, 100.0), 3),
            "fan_rpm": np.round(np.clip(fan_rpm, 0.0, None), 1),
            "true_label": true_label,
        }
    )


GENERATORS = {
    "pump": ("pump_01", generate_pump_dataset),
    "coldroom": ("coldroom_01", generate_cold_room_dataset),
    "server": ("server_01", generate_server_dataset),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic sensor telemetry CSVs for Sentinel-ML.")
    parser.add_argument(
        "--asset",
        choices=["all", "pump", "coldroom", "server"],
        default="all",
        help="Asset dataset to generate (default: all).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/synthetic"),
        help="Directory to write generated CSV datasets.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    targets = list(GENERATORS.keys()) if args.asset == "all" else [args.asset]
    for idx, key in enumerate(targets):
        prefix, fn = GENERATORS[key]
        df = fn(seed=args.seed + idx * 50, include_sensor_faults=True)
        labeled_path = args.output_dir / f"{prefix}_labeled.csv"
        df.to_csv(labeled_path, index=False)

        split_idx = int(len(df) * 0.65)
        train_unlabeled = df.iloc[:split_idx].drop(columns=["true_label"])
        train_path = args.output_dir / f"{prefix}_train.csv"
        train_unlabeled.to_csv(train_path, index=False)

        anomalies = int(df["true_label"].sum())
        print(f"[{prefix.upper()}] Generated {len(df)} rows ({anomalies} labeled anomalies):")
        print(f"  - Labeled: {labeled_path}")
        print(f"  - Train:   {train_path} ({len(train_unlabeled)} rows)")


if __name__ == "__main__":
    main()
