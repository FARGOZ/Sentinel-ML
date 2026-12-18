"""Data Drift monitoring engine using Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) test."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.core.config import AssetConfig


PSI_MODERATE_THRESHOLD = 0.10
PSI_SEVERE_THRESHOLD = 0.25
KS_PVALUE_ALERT = 0.01
KS_STAT_MODERATE = 0.20
MAX_REFERENCE_SAMPLE = 500


@dataclass
class SensorDriftMetrics:
    """Per-sensor distribution drift metrics comparing recent telemetry to training baseline."""

    sensor: str
    unit: str
    sample_count: int
    psi: float
    ks_statistic: float
    ks_pvalue: float
    baseline_median: float
    current_median: float
    median_shift: float
    status: str  # STABLE | MODERATE_DRIFT | SEVERE_DRIFT


def build_reference_profile(
    df: pd.DataFrame,
    config: AssetConfig,
    n_bins: int = 10,
) -> dict[str, dict[str, Any]]:
    """Build a compact per-sensor reference distribution profile during model training."""
    rng = np.random.default_rng(config.model.random_state)
    profile: dict[str, dict[str, Any]] = {}

    for sensor_cfg in config.sensors:
        name = sensor_cfg.name
        vals = df[name].dropna().to_numpy(dtype=float) if name in df.columns else np.array([], dtype=float)
        if len(vals) < 10:
            profile[name] = {
                "bin_edges": [],
                "expected_proportions": [],
                "reference_sample": vals.tolist(),
                "median": float(np.median(vals)) if len(vals) > 0 else 0.0,
            }
            continue

        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(vals, quantiles))
        if len(edges) < 3:
            # Near-constant sensor: build small symmetric bins around median
            med = float(np.median(vals))
            edges = np.array([med - 1.0, med - 1e-3, med + 1e-3, med + 1.0], dtype=float)

        # Widen outermost edges to capture future out-of-range shifts cleanly
        edges[0] = -np.inf
        edges[-1] = np.inf

        counts, _ = np.histogram(vals, bins=edges)
        props = np.clip(counts / max(len(vals), 1), 1e-4, 1.0)
        props = props / props.sum()

        if len(vals) > MAX_REFERENCE_SAMPLE:
            idx = rng.choice(len(vals), size=MAX_REFERENCE_SAMPLE, replace=False)
            ref_sample = vals[idx]
        else:
            ref_sample = vals

        # Replace +/-inf with None for JSON serialization
        serialized_edges = [None if not np.isfinite(e) else round(float(e), 6) for e in edges]
        profile[name] = {
            "bin_edges": serialized_edges,
            "expected_proportions": [round(float(p), 6) for p in props],
            "reference_sample": [round(float(v), 5) for v in ref_sample],
            "median": round(float(np.median(vals)), 6),
        }

    return profile


def compute_psi(
    current_values: np.ndarray,
    serialized_edges: list[float | None],
    expected_proportions: list[float],
) -> float:
    """Compute Population Stability Index (PSI) between training bins and recent observations."""
    if len(current_values) < 5 or len(serialized_edges) < 3 or not expected_proportions:
        return 0.0

    edges = np.array(
        [-np.inf if (i == 0 and e is None) else (np.inf if e is None else float(e)) for i, e in enumerate(serialized_edges)],
        dtype=float,
    )
    expected = np.clip(np.asarray(expected_proportions, dtype=float), 1e-4, 1.0)
    expected = expected / expected.sum()

    counts, _ = np.histogram(current_values, bins=edges)
    actual = np.clip(counts / max(len(current_values), 1), 1e-4, 1.0)
    actual = actual / actual.sum()

    psi_val = float(np.sum((actual - expected) * np.log(actual / expected)))
    return max(0.0, round(psi_val, 4))


def evaluate_drift(
    recent_df: pd.DataFrame,
    reference_profile: dict[str, dict[str, Any]],
    config: AssetConfig,
) -> dict[str, Any]:
    """Evaluate per-sensor PSI and 2-sample KS-test drift against a model's training reference."""
    sensor_results: list[SensorDriftMetrics] = []
    worst_rank = 0  # 0=STABLE, 1=MODERATE_DRIFT, 2=SEVERE_DRIFT

    for sensor_cfg in config.sensors:
        name = sensor_cfg.name
        ref = reference_profile.get(name)
        vals = (
            recent_df[name].dropna().to_numpy(dtype=float)
            if (not recent_df.empty and name in recent_df.columns)
            else np.array([], dtype=float)
        )

        if ref is None or len(vals) < 10 or len(ref.get("reference_sample", [])) < 10:
            sensor_results.append(
                SensorDriftMetrics(
                    sensor=name,
                    unit=sensor_cfg.unit,
                    sample_count=int(len(vals)),
                    psi=0.0,
                    ks_statistic=0.0,
                    ks_pvalue=1.0,
                    baseline_median=float(ref["median"]) if ref else 0.0,
                    current_median=round(float(np.median(vals)), 4) if len(vals) > 0 else 0.0,
                    median_shift=0.0,
                    status="STABLE",
                )
            )
            continue

        psi_val = compute_psi(vals, ref["bin_edges"], ref["expected_proportions"])
        ref_sample = np.asarray(ref["reference_sample"], dtype=float)
        ks_res = ks_2samp(ref_sample, vals)
        ks_stat = round(float(ks_res.statistic), 4)
        ks_pval = round(float(ks_res.pvalue), 6)

        base_med = round(float(ref["median"]), 4)
        curr_med = round(float(np.median(vals)), 4)
        shift = round(curr_med - base_med, 4)

        if psi_val >= PSI_SEVERE_THRESHOLD:
            status = "SEVERE_DRIFT"
            worst_rank = max(worst_rank, 2)
        elif psi_val >= PSI_MODERATE_THRESHOLD or (ks_pval < KS_PVALUE_ALERT and ks_stat >= KS_STAT_MODERATE):
            status = "MODERATE_DRIFT"
            worst_rank = max(worst_rank, 1)
        else:
            status = "STABLE"

        sensor_results.append(
            SensorDriftMetrics(
                sensor=name,
                unit=sensor_cfg.unit,
                sample_count=int(len(vals)),
                psi=psi_val,
                ks_statistic=ks_stat,
                ks_pvalue=ks_pval,
                baseline_median=base_med,
                current_median=curr_med,
                median_shift=shift,
                status=status,
            )
        )

    rank_to_status = {0: "STABLE", 1: "MODERATE_DRIFT", 2: "SEVERE_DRIFT"}
    overall = rank_to_status[worst_rank]
    return {
        "overall_status": overall,
        "retrain_recommended": overall == "SEVERE_DRIFT",
        "sensors": [
            {
                "sensor": s.sensor,
                "unit": s.unit,
                "sample_count": s.sample_count,
                "psi": s.psi,
                "ks_statistic": s.ks_statistic,
                "ks_pvalue": s.ks_pvalue,
                "baseline_median": s.baseline_median,
                "current_median": s.current_median,
                "median_shift": s.median_shift,
                "status": s.status,
            }
            for s in sensor_results
        ],
    }
