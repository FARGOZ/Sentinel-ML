"""Two-layer online & batch inference engine with real SHAP TreeExplainer explainability."""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from src.core.config import AssetConfig
from src.ml.features import build_features, feature_to_sensor_name
from src.ml.preprocess import (
    check_hard_thresholds_single,
    check_sensor_health_single,
    evaluate_operating_state_series,
)
from src.ml.train import calibrate_raw_scores, score_to_severity


@dataclass
class PredictionOutcome:
    """Structured result from the two-layer inference engine."""

    asset_code: str
    timestamp: datetime
    status: str  # NORMAL | ALERT | IDLE | STARTUP_GRACE | WARMING_UP | SENSOR_FAULT
    model_version: str | None
    is_anomaly: bool
    alert_type: str | None
    anomaly_score: float
    severity: str | None
    message: str
    root_causes: list[dict[str, Any]]


class _CachedModel:
    """In-memory cache entry holding a loaded joblib bundle and its SHAP TreeExplainer."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.bundle = bundle
        self.pipeline = bundle["pipeline"]
        self.imputer = self.pipeline.named_steps["imputer"]
        self.estimator = self.pipeline.named_steps["model"]
        self.algorithm: str = bundle["algorithm"]
        self.version: str = bundle["version"]
        self.schema_hash: str = bundle["schema_hash"]
        self.feature_names: list[str] = bundle["feature_names"]
        self.calibration: dict[str, Any] = bundle["calibration"]
        self.baseline_stats: dict[str, dict[str, float]] = bundle.get("baseline_stats", {})
        self._explainer: shap.TreeExplainer | None = None

    @property
    def explainer(self) -> shap.TreeExplainer:
        if self._explainer is None:
            self._explainer = shap.TreeExplainer(self.estimator)
        return self._explainer


_MODEL_CACHE: dict[str, _CachedModel] = {}


def load_model_bundle(
    artifact_path: str | Path,
    allowed_dir: str | Path | None = None,
    expected_sha256: str | None = None,
) -> _CachedModel:
    """Load and cache a serialized Sentinel-ML model bundle with path confinement & SHA-256 verification."""
    path = Path(artifact_path).resolve()
    if allowed_dir is not None:
        base_dir = Path(allowed_dir).resolve()
        if not path.is_relative_to(base_dir):
            raise ValueError(f"Refusing to load model artifact outside allowed directory: {path}")

    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")

    if expected_sha256:
        actual_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        if not hmac.compare_digest(actual_sha256, expected_sha256):
            raise ValueError(
                f"Model artifact integrity check failed for {path.name} "
                "(SHA-256 mismatch; refusing to deserialize)."
            )

    key = f"{path}:{expected_sha256 or ''}"
    if key not in _MODEL_CACHE:
        bundle = joblib.load(path)
        _MODEL_CACHE[key] = _CachedModel(bundle)
    return _MODEL_CACHE[key]


def clear_model_cache() -> None:
    """Clear the in-memory model & SHAP explainer cache (useful in tests)."""
    _MODEL_CACHE.clear()


def _compute_robust_z(sensor: str, value: float | None, baseline: dict[str, dict[str, float]]) -> float | None:
    if value is None or sensor not in baseline:
        return None
    med = baseline[sensor]["median"]
    mad = max(baseline[sensor]["mad"], 1e-3)
    return round(float((value - med) / mad), 2)


def _explain_with_shap(
    cached: _CachedModel,
    X_row: np.ndarray,
    readings: dict[str, float | None],
    config: AssetConfig,
) -> list[dict[str, Any]]:
    """Compute sensor-level SHAP attributions aggregated across all rolling features of each sensor."""
    X_imp = cached.imputer.transform(X_row)
    sensor_abs_imp: dict[str, float] = {s: 0.0 for s in config.sensor_names}
    sensor_signed_shap: dict[str, float] = {s: 0.0 for s in config.sensor_names}

    try:
        raw_shap = cached.explainer.shap_values(X_imp)
        if isinstance(raw_shap, list):
            # Binary classifier list output: index 1 is fault class
            vec = np.asarray(raw_shap[-1])[0]
        else:
            arr = np.asarray(raw_shap)
            if arr.ndim == 3:
                # Shape (1, n_features, 2) -> take class 1
                vec = arr[0, :, -1]
            elif arr.ndim == 2:
                vec = arr[0]
            else:
                vec = arr

        for feat_name, shap_val in zip(cached.feature_names, vec):
            sensor = feature_to_sensor_name(feat_name)
            if sensor in sensor_abs_imp:
                val_f = float(shap_val)
                # For Isolation Forest, negative SHAP pushes toward anomaly; invert sign so positive = more anomalous
                signed = -val_f if cached.algorithm == "isolation_forest" else val_f
                sensor_signed_shap[sensor] += signed
                sensor_abs_imp[sensor] += abs(val_f)
    except Exception:
        # Safe fallback to robust median/MAD deviation if SHAP encounters an unexpected edge case
        for sensor in config.sensor_names:
            rz = _compute_robust_z(sensor, readings.get(sensor), cached.baseline_stats)
            mag = abs(rz) if rz is not None else 0.0
            sensor_abs_imp[sensor] = mag
            sensor_signed_shap[sensor] = rz if rz is not None else 0.0

    total_imp = sum(sensor_abs_imp.values())
    items: list[dict[str, Any]] = []
    for sensor in config.sensor_names:
        pct = (sensor_abs_imp[sensor] / total_imp * 100.0) if total_imp > 1e-12 else (100.0 / len(config.sensor_names))
        val = readings.get(sensor)
        items.append(
            {
                "sensor": sensor,
                "value": float(val) if val is not None else None,
                "shap_value": round(sensor_signed_shap[sensor], 4),
                "robust_z_score": _compute_robust_z(sensor, val, cached.baseline_stats),
                "contribution_pct": round(pct, 2),
                "reason": None,
            }
        )

    items.sort(key=lambda x: x["contribution_pct"], reverse=True)
    return items


def predict_single(
    timestamp: datetime,
    readings: dict[str, float | None],
    recent_history: pd.DataFrame,
    config: AssetConfig,
    artifact_path: str | Path | None = None,
    allowed_models_dir: str | Path | None = None,
    expected_sha256: str | None = None,
) -> PredictionOutcome:
    """Run 2-layer online inference for a single incoming reading using its recent time window."""
    ts_utc = pd.Timestamp(timestamp)
    if ts_utc.tzinfo is None:
        ts_utc = ts_utc.tz_localize("UTC")
    else:
        ts_utc = ts_utc.tz_convert("UTC")

    # Determine operating state using combined recent history + current reading
    current_row = {"timestamp": ts_utc, **{s: readings.get(s) for s in config.sensor_names}}
    if recent_history.empty:
        combined = pd.DataFrame([current_row])
    else:
        hist = recent_history.copy()
        hist["timestamp"] = pd.to_datetime(hist["timestamp"], utc=True)
        hist = hist.loc[hist["timestamp"] < ts_utc]
        combined = pd.concat([hist, pd.DataFrame([current_row])], ignore_index=True)

    combined = combined.sort_values("timestamp").reset_index(drop=True)
    op_state = evaluate_operating_state_series(combined, config)
    is_running = bool(op_state["is_running"].iloc[-1])
    in_startup_grace = bool(op_state["in_startup_grace"].iloc[-1])

    # Layer 1A: Sensor health (missing, out-of-range, flatline) — runs regardless of ML model
    hist_before = combined.iloc[:-1]
    health_finding = check_sensor_health_single(readings, hist_before, config, is_running=is_running)
    if health_finding is not None:
        return PredictionOutcome(
            asset_code=config.asset.code,
            timestamp=ts_utc.to_pydatetime(),
            status="SENSOR_FAULT",
            model_version=None,
            is_anomaly=True,
            alert_type=health_finding.alert_type,
            anomaly_score=1.0,
            severity=health_finding.severity,
            message=health_finding.message,
            root_causes=health_finding.root_causes,
        )

    # Operating state gate: IDLE or STARTUP_GRACE
    if not is_running:
        return PredictionOutcome(
            asset_code=config.asset.code,
            timestamp=ts_utc.to_pydatetime(),
            status="IDLE",
            model_version=None,
            is_anomaly=False,
            alert_type=None,
            anomaly_score=0.0,
            severity=None,
            message="Asset is idle (running_condition not met); ML evaluation skipped.",
            root_causes=[],
        )

    if in_startup_grace:
        return PredictionOutcome(
            asset_code=config.asset.code,
            timestamp=ts_utc.to_pydatetime(),
            status="STARTUP_GRACE",
            model_version=None,
            is_anomaly=False,
            alert_type=None,
            anomaly_score=0.0,
            severity=None,
            message="Asset is within startup_grace_minutes; transient startup readings ignored.",
            root_causes=[],
        )

    # Layer 1B: Hard deterministic safety thresholds (HH / LL / Warn)
    threshold_finding = check_hard_thresholds_single(readings, config)
    if threshold_finding is not None:
        return PredictionOutcome(
            asset_code=config.asset.code,
            timestamp=ts_utc.to_pydatetime(),
            status="ALERT",
            model_version=None,
            is_anomaly=True,
            alert_type=threshold_finding.alert_type,
            anomaly_score=0.95 if threshold_finding.severity == "HIGH" else 0.75,
            severity=threshold_finding.severity,
            message=threshold_finding.message,
            root_causes=threshold_finding.root_causes,
        )

    # Layer 2: Multivariate ML Inference
    if artifact_path is None:
        return PredictionOutcome(
            asset_code=config.asset.code,
            timestamp=ts_utc.to_pydatetime(),
            status="NORMAL",
            model_version=None,
            is_anomaly=False,
            alert_type=None,
            anomaly_score=0.0,
            severity=None,
            message="Layer 1 checks passed. No active ML model trained yet for this asset.",
            root_causes=[],
        )

    cached = load_model_bundle(
        artifact_path,
        allowed_dir=allowed_models_dir,
        expected_sha256=expected_sha256,
    )
    expected_hash = config.compute_schema_hash()
    if cached.schema_hash != expected_hash:
        raise ValueError(
            f"Asset YAML configuration changed since model '{cached.version}' was trained "
            f"(expected schema_hash={expected_hash[:12]}, model={cached.schema_hash[:12]}). "
            "Retrain the model for this asset."
        )

    # Filter combined history to valid running rows (excluding idle/grace) for consistent features
    running_mask = op_state["is_running"] & (~op_state["in_startup_grace"])
    running_window = combined.loc[running_mask].reset_index(drop=True)

    feat_df, _ = build_features(running_window, config, drop_unready=False)
    if feat_df.empty or not bool(feat_df["__window_ready"].iloc[-1]):
        return PredictionOutcome(
            asset_code=config.asset.code,
            timestamp=ts_utc.to_pydatetime(),
            status="WARMING_UP",
            model_version=cached.version,
            is_anomaly=False,
            alert_type=None,
            anomaly_score=0.0,
            severity=None,
            message=(
                f"Warming up rolling window (need at least {config.features.min_samples_in_window} "
                f"contiguous running samples within {config.features.short_window_minutes} min)."
            ),
            root_causes=[],
        )

    X_row = feat_df.iloc[[-1]][cached.feature_names].to_numpy(dtype=float)

    if cached.algorithm == "isolation_forest":
        raw_score = -cached.pipeline.decision_function(X_row)
    else:
        raw_score = cached.pipeline.predict_proba(X_row)[:, 1]

    cal_score = float(calibrate_raw_scores(raw_score, cached.calibration)[0])
    severity = score_to_severity(cal_score, cached.calibration)
    is_anomaly = severity is not None

    root_causes = _explain_with_shap(cached, X_row, readings, config)
    top_sensor = root_causes[0]["sensor"] if root_causes else "unknown"
    top_pct = root_causes[0]["contribution_pct"] if root_causes else 0.0

    if is_anomaly:
        msg = (
            f"Multivariate anomaly detected ({severity}, score={cal_score:.2f}). "
            f"Primary SHAP driver: {top_sensor} ({top_pct:.1f}%)."
        )
        return PredictionOutcome(
            asset_code=config.asset.code,
            timestamp=ts_utc.to_pydatetime(),
            status="ALERT",
            model_version=cached.version,
            is_anomaly=True,
            alert_type="ML_ANOMALY",
            anomaly_score=round(cal_score, 4),
            severity=severity,
            message=msg,
            root_causes=root_causes,
        )

    return PredictionOutcome(
        asset_code=config.asset.code,
        timestamp=ts_utc.to_pydatetime(),
        status="NORMAL",
        model_version=cached.version,
        is_anomaly=False,
        alert_type=None,
        anomaly_score=round(cal_score, 4),
        severity=None,
        message="Operating within learned multivariate baseline.",
        root_causes=root_causes,
    )
