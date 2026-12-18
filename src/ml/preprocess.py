"""Layer 1 deterministic sensor health checks, operating state evaluation, and preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from src.core.config import AssetConfig, SensorConfig


@dataclass
class DeterministicFinding:
    """Result from Layer 1 deterministic sensor health or hard threshold checks."""

    alert_type: str  # "SENSOR_HEALTH" | "THRESHOLD"
    severity: str    # "LOW" | "MEDIUM" | "HIGH"
    message: str
    root_causes: list[dict[str, Any]]


def normalize_telemetry_dataframe(df: pd.DataFrame, config: AssetConfig) -> pd.DataFrame:
    """Sort chronologically, parse UTC timestamps, and deduplicate timestamps."""
    if "timestamp" not in df.columns:
        raise ValueError("Input dataset must contain a 'timestamp' column.")

    missing_sensors = [s for s in config.sensor_names if s not in df.columns]
    if missing_sensors:
        raise ValueError(f"Input dataset is missing configured sensor columns: {missing_sensors}")

    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    out = out.dropna(subset=["timestamp"])
    out = out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

    for sensor in config.sensor_names:
        out[sensor] = pd.to_numeric(out[sensor], errors="coerce")

    if "true_label" in out.columns:
        out["true_label"] = pd.to_numeric(out["true_label"], errors="coerce")

    return out


def evaluate_operating_state_series(df: pd.DataFrame, config: AssetConfig) -> pd.DataFrame:
    """Compute is_running and in_startup_grace flags over a chronological DataFrame."""
    out = pd.DataFrame(index=df.index)
    rc = config.operating_state.running_condition

    if rc is None:
        out["is_running"] = True
        out["in_startup_grace"] = False
        return out

    series = df[rc.sensor]
    if rc.operator == ">":
        is_running = series > rc.value
    elif rc.operator == ">=":
        is_running = series >= rc.value
    elif rc.operator == "<":
        is_running = series < rc.value
    elif rc.operator == "<=":
        is_running = series <= rc.value
    elif rc.operator == "==":
        is_running = series == rc.value
    else:
        is_running = series != rc.value

    is_running = is_running.fillna(False).astype(bool)
    out["is_running"] = is_running

    grace_minutes = config.sampling.startup_grace_minutes
    if grace_minutes <= 0:
        out["in_startup_grace"] = False
        return out

    # Identify transitions from False -> True (equipment startup)
    prev_running = is_running.shift(1, fill_value=True)
    startup_mask = is_running & (~prev_running)
    in_grace = np.zeros(len(df), dtype=bool)

    timestamps = df["timestamp"]
    grace_delta = timedelta(minutes=int(grace_minutes))
    last_startup_ts: pd.Timestamp | None = None

    for i in range(len(df)):
        if not is_running.iloc[i]:
            last_startup_ts = None
            continue
        if startup_mask.iloc[i]:
            last_startup_ts = timestamps.iloc[i]
        if last_startup_ts is not None:
            if (timestamps.iloc[i] - last_startup_ts) < grace_delta:
                in_grace[i] = True

    out["in_startup_grace"] = in_grace
    return out


def detect_flatline_mask(series: pd.Series, max_repeats: int, is_running: pd.Series) -> pd.Series:
    """Flag points where a sensor reports the exact same value >= max_repeats times while running."""
    n = len(series)
    flat = np.zeros(n, dtype=bool)
    if n < max_repeats:
        return pd.Series(flat, index=series.index)

    run_len = 0
    prev_val: float | None = None

    for i in range(n):
        val = series.iloc[i]
        running = bool(is_running.iloc[i])
        if not running or pd.isna(val):
            run_len = 0
            prev_val = None
            continue

        if prev_val is not None and np.isclose(val, prev_val, rtol=0.0, atol=1e-9):
            run_len += 1
        else:
            run_len = 1
            prev_val = float(val)

        if run_len >= max_repeats:
            flat[i] = True

    return pd.Series(flat, index=series.index)


def evaluate_sensor_health_batch(df: pd.DataFrame, config: AssetConfig) -> pd.DataFrame:
    """Evaluate missing, out-of-range, and flatline sensor health flags across a batch."""
    op_state = evaluate_operating_state_series(df, config)
    is_running = op_state["is_running"]

    health = pd.DataFrame(index=df.index)
    health["is_running"] = is_running
    health["in_startup_grace"] = op_state["in_startup_grace"]
    any_fault = pd.Series(False, index=df.index)

    for sensor_cfg in config.sensors:
        name = sensor_cfg.name
        low, high = sensor_cfg.physical_range
        s = df[name]

        is_missing = s.isna()
        is_oor = (~is_missing) & ((s < low) | (s > high))
        is_flat = detect_flatline_mask(s, sensor_cfg.flatline_max_repeats, is_running)

        sensor_fault = is_missing | is_oor | is_flat
        health[f"{name}__fault"] = sensor_fault
        any_fault = any_fault | sensor_fault

    health["has_sensor_fault"] = any_fault
    return health


def check_sensor_health_single(
    readings: dict[str, float | None],
    recent_history: pd.DataFrame,
    config: AssetConfig,
    is_running: bool,
) -> DeterministicFinding | None:
    """Layer 1 sensor health check for a single incoming reading (missing, OOR, flatline)."""
    faults: list[dict[str, Any]] = []
    reasons: list[str] = []

    for sensor_cfg in config.sensors:
        name = sensor_cfg.name
        val = readings.get(name)
        low, high = sensor_cfg.physical_range

        if val is None or (isinstance(val, float) and np.isnan(val)):
            reason = f"Missing/NaN reading for {name}"
            reasons.append(reason)
            faults.append({"sensor": name, "value": None, "reason": reason})
            continue

        if val < low or val > high:
            reason = f"{name}={val} {sensor_cfg.unit} outside physical range [{low}, {high}]"
            reasons.append(reason)
            faults.append({"sensor": name, "value": float(val), "reason": reason})
            continue

        if is_running and not recent_history.empty and name in recent_history.columns:
            tail = recent_history[name].dropna().tail(sensor_cfg.flatline_max_repeats - 1)
            if len(tail) >= sensor_cfg.flatline_max_repeats - 1 and np.allclose(
                tail.to_numpy(dtype=float), float(val), rtol=0.0, atol=1e-9
            ):
                reason = (
                    f"{name} flatlined at {val} {sensor_cfg.unit} for "
                    f">={sensor_cfg.flatline_max_repeats} consecutive running readings"
                )
                reasons.append(reason)
                faults.append({"sensor": name, "value": float(val), "reason": reason})

    if not faults:
        return None

    pct = round(100.0 / len(faults), 2)
    root_causes = [
        {
            "sensor": f["sensor"],
            "value": f["value"],
            "shap_value": None,
            "robust_z_score": None,
            "contribution_pct": pct,
            "reason": f["reason"],
        }
        for f in faults
    ]
    return DeterministicFinding(
        alert_type="SENSOR_HEALTH",
        severity="HIGH",
        message="Sensor health fault detected: " + "; ".join(reasons),
        root_causes=root_causes,
    )


def check_hard_thresholds_single(
    readings: dict[str, float | None],
    config: AssetConfig,
) -> DeterministicFinding | None:
    """Layer 1 deterministic safety threshold check (crit_low/crit_high/warn_low/warn_high)."""
    breaches: list[tuple[str, str, float, str]] = []  # (severity, sensor, value, reason)

    for sensor_cfg in config.sensors:
        val = readings.get(sensor_cfg.name)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        th = sensor_cfg.hard_thresholds
        v = float(val)
        u = sensor_cfg.unit

        if th.crit_high is not None and v >= th.crit_high:
            breaches.append(("HIGH", sensor_cfg.name, v, f"{sensor_cfg.name}={v} {u} >= crit_high ({th.crit_high})"))
        elif th.crit_low is not None and v <= th.crit_low:
            breaches.append(("HIGH", sensor_cfg.name, v, f"{sensor_cfg.name}={v} {u} <= crit_low ({th.crit_low})"))
        elif th.warn_high is not None and v >= th.warn_high:
            breaches.append(("MEDIUM", sensor_cfg.name, v, f"{sensor_cfg.name}={v} {u} >= warn_high ({th.warn_high})"))
        elif th.warn_low is not None and v <= th.warn_low:
            breaches.append(("MEDIUM", sensor_cfg.name, v, f"{sensor_cfg.name}={v} {u} <= warn_low ({th.warn_low})"))

    if not breaches:
        return None

    overall_severity = "HIGH" if any(b[0] == "HIGH" for b in breaches) else "MEDIUM"
    pct = round(100.0 / len(breaches), 2)
    root_causes = [
        {
            "sensor": b[1],
            "value": b[2],
            "shap_value": None,
            "robust_z_score": None,
            "contribution_pct": pct,
            "reason": b[3],
        }
        for b in breaches
    ]
    return DeterministicFinding(
        alert_type="THRESHOLD",
        severity=overall_severity,
        message="Hard threshold breached: " + "; ".join(b[3] for b in breaches),
        root_causes=root_causes,
    )


def prepare_ml_dataframe(df: pd.DataFrame, config: AssetConfig) -> tuple[pd.DataFrame, dict[str, int]]:
    """Prepare clean running telemetry for ML feature engineering without hiding sensor faults."""
    clean = normalize_telemetry_dataframe(df, config)
    health = evaluate_sensor_health_batch(clean, config)

    stats = {
        "raw_rows": int(len(clean)),
        "idle_rows_excluded": int((~health["is_running"]).sum()),
        "startup_grace_rows_excluded": int(health["in_startup_grace"].sum()),
        "sensor_fault_rows_excluded": int(health["has_sensor_fault"].sum()),
    }

    valid_mask = health["is_running"] & (~health["in_startup_grace"]) & (~health["has_sensor_fault"])
    filtered = clean.loc[valid_mask].reset_index(drop=True)
    stats["valid_running_rows"] = int(len(filtered))
    return filtered, stats


def classify_sensor_quality(value: float | None, sensor_cfg: SensorConfig) -> str:
    """Return a storage quality flag for a single sensor reading."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "MISSING"
    low, high = sensor_cfg.physical_range
    if value < low or value > high:
        return "OUT_OF_RANGE"
    return "OK"
