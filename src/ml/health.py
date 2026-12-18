"""Asset Health Index (0-100%) and linear Time-to-Threshold (lightweight RUL proxy) estimator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.core.config import AssetConfig


MIN_TREND_SAMPLES = 6
MIN_R_SQUARED = 0.35
MAX_HORIZON_HOURS = 720.0  # 30 days


def estimate_time_to_threshold(
    running_df: pd.DataFrame,
    config: AssetConfig,
) -> list[dict[str, Any]]:
    """Estimate hours remaining until crit_high / crit_low breach for each sensor via OLS trend."""
    results: list[dict[str, Any]] = []

    if running_df.empty:
        return [
            {
                "sensor": s.name,
                "unit": s.unit,
                "current_value": None,
                "slope_per_hour": 0.0,
                "r_squared": 0.0,
                "target_threshold": s.hard_thresholds.crit_high or s.hard_thresholds.crit_low,
                "threshold_type": "crit_high" if s.hard_thresholds.crit_high is not None else (
                    "crit_low" if s.hard_thresholds.crit_low is not None else None
                ),
                "hours_to_critical": None,
                "status": "STABLE",
            }
            for s in config.sensors
        ]

    work = running_df.sort_values("timestamp").reset_index(drop=True)
    ts = pd.to_datetime(work["timestamp"], utc=True)
    t_hours = (ts - ts.iloc[0]).dt.total_seconds().to_numpy(dtype=float) / 3600.0

    for sensor_cfg in config.sensors:
        name = sensor_cfg.name
        th = sensor_cfg.hard_thresholds
        if name not in work.columns:
            continue

        valid = work[name].notna().to_numpy()
        y = work.loc[valid, name].to_numpy(dtype=float)
        x = t_hours[valid]

        if len(y) == 0:
            continue

        current_val = float(y[-1])
        slope = 0.0
        r2 = 0.0

        if len(y) >= MIN_TREND_SAMPLES and (x[-1] - x[0]) > 1e-4:
            x_c = x - x.mean()
            y_c = y - y.mean()
            denom = float(np.dot(x_c, x_c))
            if denom > 1e-12:
                slope = float(np.dot(x_c, y_c) / denom)
                y_pred = y.mean() + slope * x_c
                ss_res = float(np.sum((y - y_pred) ** 2))
                ss_tot = float(np.sum(y_c ** 2))
                r2 = max(0.0, 1.0 - (ss_res / ss_tot)) if ss_tot > 1e-12 else 0.0

        status = "STABLE"
        hours_to_crit: float | None = None
        target_th: float | None = None
        th_type: str | None = None

        # Check already breached critical thresholds first
        if th.crit_high is not None and current_val >= th.crit_high:
            status = "BREACHED"
            hours_to_crit = 0.0
            target_th = th.crit_high
            th_type = "crit_high"
        elif th.crit_low is not None and current_val <= th.crit_low:
            status = "BREACHED"
            hours_to_crit = 0.0
            target_th = th.crit_low
            th_type = "crit_low"
        elif r2 >= MIN_R_SQUARED:
            if th.crit_high is not None and slope > 1e-6:
                eta = (th.crit_high - current_val) / slope
                if 0.0 < eta <= MAX_HORIZON_HOURS:
                    status = "APPROACHING"
                    hours_to_crit = round(float(eta), 2)
                    target_th = th.crit_high
                    th_type = "crit_high"
            elif th.crit_low is not None and slope < -1e-6:
                eta = (current_val - th.crit_low) / abs(slope)
                if 0.0 < eta <= MAX_HORIZON_HOURS:
                    status = "APPROACHING"
                    hours_to_crit = round(float(eta), 2)
                    target_th = th.crit_low
                    th_type = "crit_low"

        results.append(
            {
                "sensor": name,
                "unit": sensor_cfg.unit,
                "current_value": round(current_val, 3),
                "slope_per_hour": round(slope, 4),
                "r_squared": round(r2, 4),
                "target_threshold": target_th,
                "threshold_type": th_type,
                "hours_to_critical": hours_to_crit,
                "status": status,
            }
        )

    return results


def compute_asset_health_index(
    recent_alerts: list[dict[str, Any]],
    drift_status: str | None,
    ttt_items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute transparent 0-100% Asset Health Index with explicit penalty breakdown."""
    sensor_fault_count = sum(1 for a in recent_alerts if a["alert_type"] == "SENSOR_HEALTH")
    th_high_count = sum(1 for a in recent_alerts if a["alert_type"] == "THRESHOLD" and a["severity"] == "HIGH")
    th_med_count = sum(1 for a in recent_alerts if a["alert_type"] == "THRESHOLD" and a["severity"] == "MEDIUM")
    ml_alerts = [a for a in recent_alerts if a["alert_type"] == "ML_ANOMALY"]

    # Weighted penalties (max total 100)
    sensor_penalty = min(30.0, sensor_fault_count * 15.0)
    threshold_penalty = min(35.0, th_high_count * 20.0 + th_med_count * 10.0)

    if ml_alerts:
        max_ml_score = max(float(a["anomaly_score"]) for a in ml_alerts)
        ml_penalty = min(25.0, round(max_ml_score * 15.0 + min(len(ml_alerts), 5) * 2.0, 2))
    else:
        ml_penalty = 0.0

    drift_penalty = 10.0 if drift_status == "SEVERE_DRIFT" else (5.0 if drift_status == "MODERATE_DRIFT" else 0.0)

    # Extra urgency penalty if a sensor is already breaching or < 12h from critical
    ttt_penalty = 0.0
    for item in ttt_items:
        if item["status"] == "BREACHED":
            ttt_penalty = max(ttt_penalty, 15.0)
        elif item["status"] == "APPROACHING" and item["hours_to_critical"] is not None:
            if item["hours_to_critical"] <= 12.0:
                ttt_penalty = max(ttt_penalty, 10.0)

    total_penalty = min(100.0, sensor_penalty + threshold_penalty + ml_penalty + drift_penalty + ttt_penalty)
    health_score = round(max(0.0, 100.0 - total_penalty), 1)

    if health_score >= 80.0:
        status = "HEALTHY"
    elif health_score >= 55.0:
        status = "DEGRADING"
    elif health_score >= 30.0:
        status = "WARNING"
    else:
        status = "CRITICAL"

    return {
        "health_score": health_score,
        "status": status,
        "penalties": {
            "sensor_health": sensor_penalty,
            "hard_thresholds": threshold_penalty,
            "ml_anomalies": ml_penalty,
            "data_drift": drift_penalty,
            "trend_urgency": ttt_penalty,
        },
    }
