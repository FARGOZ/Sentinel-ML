"""Dual ML training engine (Isolation Forest / Random Forest) with calibrated scoring and MLOps registry."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.core.config import AssetConfig, get_settings
from src.ml.drift import build_reference_profile
from src.ml.features import build_features
from src.ml.preprocess import prepare_ml_dataframe
from src.models.db_models import Asset, ModelVersion


@dataclass
class TrainResult:
    """In-memory summary of a completed training run."""

    asset_code: str
    model_name: str
    algorithm: str
    version: str
    schema_hash: str
    rows_ingested: int
    training_samples: int
    feature_names: list[str]
    metrics: dict[str, Any]
    calibration: dict[str, Any]
    artifact_path: Path
    metadata_path: Path
    trained_at: datetime


def fit_score_calibration(raw_scores: np.ndarray, config: AssetConfig) -> dict[str, Any]:
    """Compute empirical percentile anchors to map raw IF anomaly scores monotonically to [0.0, 1.0]."""
    pct = config.model.severity_percentiles
    p_min = float(np.percentile(raw_scores, 1.0))
    p_mid = float(np.percentile(raw_scores, 50.0))
    p_low = float(np.percentile(raw_scores, pct.low))
    p_med = float(np.percentile(raw_scores, pct.medium))
    p_high = float(np.percentile(raw_scores, pct.high))
    p_top = max(float(np.max(raw_scores)), p_high + 0.05)

    # Ensure strictly non-decreasing anchors with tiny epsilon guard
    anchors_x = [p_min, p_mid, p_low, p_med, p_high, p_top]
    for i in range(1, len(anchors_x)):
        if anchors_x[i] <= anchors_x[i - 1]:
            anchors_x[i] = anchors_x[i - 1] + 1e-6

    anchors_y = [0.0, 0.25, 0.50, 0.70, 0.85, 0.98]
    return {
        "method": "percentile_piecewise",
        "anchors_x": anchors_x,
        "anchors_y": anchors_y,
        "severity_thresholds": {"LOW": 0.50, "MEDIUM": 0.70, "HIGH": 0.85},
    }


def calibrate_raw_scores(raw_scores: np.ndarray, calibration: dict[str, Any]) -> np.ndarray:
    """Map raw anomaly scores into [0.0, 1.0] using stored calibration anchors."""
    if calibration.get("method") == "probability_identity":
        return np.clip(raw_scores, 0.0, 1.0)

    anchors_x = np.asarray(calibration["anchors_x"], dtype=float)
    anchors_y = np.asarray(calibration["anchors_y"], dtype=float)

    scores = np.interp(raw_scores, anchors_x, anchors_y)
    # Smoothly saturate scores exceeding p_top into [0.98, 1.0]
    above = raw_scores > anchors_x[-1]
    if np.any(above):
        span = max(anchors_x[-1] - anchors_x[-2], 1e-4)
        excess = (raw_scores[above] - anchors_x[-1]) / span
        scores[above] = 0.98 + 0.02 * (1.0 - np.exp(-excess))

    return np.clip(scores, 0.0, 1.0)


def score_to_severity(score: float, calibration: dict[str, Any]) -> str | None:
    """Classify a calibrated score in [0.0, 1.0] into LOW, MEDIUM, HIGH, or None (normal)."""
    th = calibration.get("severity_thresholds", {"LOW": 0.50, "MEDIUM": 0.70, "HIGH": 0.85})
    if score >= th["HIGH"]:
        return "HIGH"
    if score >= th["MEDIUM"]:
        return "MEDIUM"
    if score >= th["LOW"]:
        return "LOW"
    return None


def _compute_robust_baseline(df: pd.DataFrame, config: AssetConfig) -> dict[str, dict[str, float]]:
    """Compute per-sensor median and MAD (robust scale) over training running telemetry."""
    baseline: dict[str, dict[str, float]] = {}
    for sensor in config.sensor_names:
        vals = df[sensor].dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            baseline[sensor] = {"median": 0.0, "mad": 1.0}
            continue
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        # Consistent estimator for normal distribution: 1.4826 * MAD, with floor to avoid div-by-zero
        robust_std = max(1.4826 * mad, float(np.std(vals)) * 0.1, 1e-3)
        baseline[sensor] = {"median": round(med, 6), "mad": round(robust_std, 6)}
    return baseline


def _next_version_tag(algorithm: str, existing_count: int) -> str:
    prefix = "IF" if algorithm == "isolation_forest" else "RF"
    return f"{prefix}-v1.0.{existing_count}"


def train_model(
    df: pd.DataFrame,
    config: AssetConfig,
    models_dir: str | Path | None = None,
    mode_override: str | None = None,
    version: str | None = None,
) -> TrainResult:
    """Train an Isolation Forest (unsupervised) or Random Forest (supervised) pipeline."""
    algorithm = mode_override or config.model.mode
    if algorithm not in ("isolation_forest", "random_forest"):
        raise ValueError(f"Unsupported model mode: {algorithm}")

    clean_df, prep_stats = prepare_ml_dataframe(df, config)
    feat_df, feature_names = build_features(clean_df, config, drop_unready=True)

    if len(feat_df) < 20:
        raise ValueError(
            f"Not enough valid running samples after feature engineering ({len(feat_df)} rows; need >= 20)."
        )

    X = feat_df[feature_names].to_numpy(dtype=float)
    baseline_stats = _compute_robust_baseline(clean_df, config)
    reference_profile = build_reference_profile(clean_df, config)
    metrics: dict[str, Any] = {"preprocessing": prep_stats}

    if algorithm == "isolation_forest":
        pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    IsolationForest(
                        n_estimators=config.model.n_estimators,
                        contamination=config.model.contamination,
                        random_state=config.model.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        pipeline.fit(X)
        raw_scores = -pipeline.decision_function(X)
        calibration = fit_score_calibration(raw_scores, config)
        cal_scores = calibrate_raw_scores(raw_scores, calibration)
        preds = (cal_scores >= 0.50).astype(int)

        metrics["anomaly_rate_train"] = round(float(preds.mean()), 4)
        metrics["score_quantiles"] = {
            "p50": round(float(np.percentile(cal_scores, 50)), 4),
            "p95": round(float(np.percentile(cal_scores, 95)), 4),
            "p99": round(float(np.percentile(cal_scores, 99)), 4),
        }

        # If ground-truth labels exist in the CSV, evaluate unsupervised performance without leaking them
        if "true_label" in feat_df.columns and feat_df["true_label"].notna().any():
            labeled_mask = feat_df["true_label"].notna()
            y_true = feat_df.loc[labeled_mask, "true_label"].astype(int).to_numpy()
            y_pred = preds[labeled_mask.to_numpy()]
            metrics["evaluation_on_labels"] = _classification_metrics(y_true, y_pred)

        training_samples = int(len(X))

    else:
        if "true_label" not in feat_df.columns or feat_df["true_label"].isna().all():
            raise ValueError("Supervised 'random_forest' mode requires a non-empty 'true_label' (0/1) column.")

        labeled = feat_df.dropna(subset=["true_label"]).reset_index(drop=True)
        y_all = labeled["true_label"].astype(int).to_numpy()
        X_all = labeled[feature_names].to_numpy(dtype=float)

        if len(np.unique(y_all)) < 2:
            raise ValueError("Supervised training requires both normal (0) and fault (1) labels.")

        # Strict chronological split (80% train / 20% future validation) — zero data leakage
        split_idx = int(len(X_all) * 0.8)
        X_train, X_val = X_all[:split_idx], X_all[split_idx:]
        y_train, y_val = y_all[:split_idx], y_all[split_idx:]

        if len(np.unique(y_train)) < 2:
            # Fallback: adjust split only if all positives happen to fall in the final 20%
            raise ValueError(
                "Chronological 80/20 split has only one class in training partition. "
                "Provide historical faults across earlier timestamps or use isolation_forest."
            )

        pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=config.model.n_estimators,
                        class_weight="balanced",
                        random_state=config.model.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        pipeline.fit(X_train, y_train)
        calibration = {
            "method": "probability_identity",
            "severity_thresholds": {"LOW": 0.50, "MEDIUM": 0.70, "HIGH": 0.85},
        }

        val_probs = pipeline.predict_proba(X_val)[:, 1]
        val_preds = (val_probs >= 0.50).astype(int)
        metrics["validation_temporal_split"] = _classification_metrics(y_val, val_preds)
        metrics["train_samples"] = int(len(X_train))
        metrics["val_samples"] = int(len(X_val))
        training_samples = int(len(X_train))

    trained_at = datetime.now(timezone.utc)
    schema_hash = config.compute_schema_hash()
    target_dir = Path(models_dir) if models_dir is not None else get_settings().models_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    ver = version or f"{'IF' if algorithm == 'isolation_forest' else 'RF'}-{trained_at.strftime('%Y%m%d%H%M%S')}"
    model_name = f"{config.asset.code}_{algorithm}"
    safe_base = f"{config.asset.code}_{ver}".replace(" ", "_")
    artifact_path = target_dir / f"{safe_base}.joblib"
    metadata_path = target_dir / f"{safe_base}.json"

    bundle = {
        "pipeline": pipeline,
        "asset_code": config.asset.code,
        "algorithm": algorithm,
        "version": ver,
        "schema_hash": schema_hash,
        "feature_names": feature_names,
        "calibration": calibration,
        "baseline_stats": baseline_stats,
        "reference_profile": reference_profile,
        "trained_at": trained_at.isoformat(),
    }
    joblib.dump(bundle, artifact_path)
    artifact_sha256 = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    calibration["artifact_sha256"] = artifact_sha256

    metadata = {
        "asset_code": config.asset.code,
        "model_name": model_name,
        "algorithm": algorithm,
        "version": ver,
        "schema_hash": schema_hash,
        "artifact_sha256": artifact_sha256,
        "feature_names": feature_names,
        "calibration": calibration,
        "baseline_stats": baseline_stats,
        "metrics": metrics,
        "artifact_path": str(artifact_path),
        "trained_at": trained_at.isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return TrainResult(
        asset_code=config.asset.code,
        model_name=model_name,
        algorithm=algorithm,
        version=ver,
        schema_hash=schema_hash,
        rows_ingested=int(len(df)),
        training_samples=training_samples,
        feature_names=feature_names,
        metrics=metrics,
        calibration=calibration,
        artifact_path=artifact_path,
        metadata_path=metadata_path,
        trained_at=trained_at,
    )


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "false_alarm_rate": round(float(false_alarm_rate), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def register_model_version(
    db: Session,
    asset: Asset,
    result: TrainResult,
) -> ModelVersion:
    """Persist a trained model version in SQL and promote it as the active model for this asset."""
    existing = db.scalars(
        select(ModelVersion).where(ModelVersion.asset_id == asset.id, ModelVersion.is_active.is_(True))
    ).all()
    for prev in existing:
        prev.is_active = False

    record = ModelVersion(
        asset_id=asset.id,
        model_name=result.model_name,
        algorithm=result.algorithm,
        version=result.version,
        is_active=True,
        schema_hash=result.schema_hash,
        feature_names_json=json.dumps(result.feature_names),
        metrics_json=json.dumps(result.metrics),
        calibration_json=json.dumps(result.calibration),
        artifact_path=str(result.artifact_path),
        trained_at=result.trained_at,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record
