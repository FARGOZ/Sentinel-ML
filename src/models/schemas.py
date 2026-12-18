"""Pydantic v2 API contracts for Sentinel-ML REST endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


AlertType = Literal["SENSOR_HEALTH", "THRESHOLD", "ML_ANOMALY"]
SeverityLevel = Literal["LOW", "MEDIUM", "HIGH"]
OperatorFeedback = Literal["PENDING", "CONFIRMED_FAULT", "FALSE_ALARM"]
InferenceStatus = Literal["NORMAL", "ALERT", "IDLE", "STARTUP_GRACE", "WARMING_UP", "SENSOR_FAULT"]


class HealthResponse(BaseModel):
    """API health status and active model summary."""

    status: Literal["ok"] = "ok"
    version: str
    database_connected: bool
    configured_assets: list[str]
    active_models: dict[str, str]


class AssetSummary(BaseModel):
    """Summary of a configured asset and its active model."""

    code: str
    equipment_type: str
    description: str
    sensors: list[str]
    model_mode: str
    active_model_version: str | None = None


class RootCauseItem(BaseModel):
    """Sensor-level contribution explaining an alert."""

    sensor: str
    value: float | None = None
    shap_value: float | None = None
    robust_z_score: float | None = None
    contribution_pct: float = Field(..., ge=0.0, le=100.0)
    reason: str | None = None


class PredictRequest(BaseModel):
    """Single timestamped telemetry reading for online inference."""

    asset_code: str = Field(..., min_length=1, max_length=60)
    timestamp: datetime
    readings: dict[str, float | None] = Field(..., min_length=1)
    persist: bool = Field(default=True, description="Persist the incoming reading to SQL storage.")


class BatchPredictRequest(BaseModel):
    """Chronological batch of telemetry readings for a single asset (capped at 1000 per request)."""

    asset_code: str = Field(..., min_length=1, max_length=60)
    records: list[PredictRequest] = Field(..., min_length=1, max_length=1000)


class PredictResponse(BaseModel):
    """Online inference response covering Layer 1 deterministic checks and Layer 2 ML."""

    asset_code: str
    timestamp: datetime
    status: InferenceStatus
    model_version: str | None = None
    is_anomaly: bool
    alert_type: AlertType | None = None
    anomaly_score: float = Field(..., ge=0.0, le=1.0)
    severity: SeverityLevel | None = None
    message: str
    root_causes: list[RootCauseItem] = Field(default_factory=list)
    alert_id: int | None = None


class TrainResponse(BaseModel):
    """Response returned after training and registering a new model version."""

    asset_code: str
    model_id: int
    model_name: str
    algorithm: str
    version: str
    schema_hash: str
    rows_ingested: int
    training_samples: int
    feature_count: int
    metrics: dict[str, Any]
    artifact_path: str
    trained_at: datetime


class AlertResponse(BaseModel):
    """Serialized anomaly or sensor health alert record."""

    id: int
    asset_code: str
    model_version: str | None = None
    timestamp: datetime
    alert_type: AlertType
    anomaly_score: float
    severity: SeverityLevel
    message: str
    root_causes: list[RootCauseItem]
    reviewed: bool
    operator_feedback: OperatorFeedback
    created_at: datetime


class AlertReviewRequest(BaseModel):
    """Operator review payload enabling Human-in-the-Loop labeling."""

    reviewed: bool = True
    operator_feedback: OperatorFeedback = "PENDING"


class ModelVersionResponse(BaseModel):
    """Registered model version metadata from the MLOps registry."""

    id: int
    asset_code: str
    model_name: str
    algorithm: str
    version: str
    is_active: bool
    schema_hash: str
    metrics: dict[str, Any]
    artifact_path: str
    trained_at: datetime


DriftStatus = Literal["STABLE", "MODERATE_DRIFT", "SEVERE_DRIFT"]


class SensorDriftItem(BaseModel):
    """Per-sensor PSI and KS-test drift report."""

    sensor: str
    unit: str
    sample_count: int
    psi: float
    ks_statistic: float
    ks_pvalue: float
    baseline_median: float
    current_median: float
    median_shift: float
    status: DriftStatus


class DriftReportResponse(BaseModel):
    """Asset-level data drift monitoring report against the active model baseline."""

    asset_code: str
    model_version: str
    window_hours: int
    total_running_samples: int
    overall_status: DriftStatus
    retrain_recommended: bool
    sensors: list[SensorDriftItem]


HealthStatus = Literal["HEALTHY", "DEGRADING", "WARNING", "CRITICAL"]
TrendStatus = Literal["STABLE", "APPROACHING", "BREACHED"]


class TimeToThresholdItem(BaseModel):
    """Linear drift projection estimating hours until a critical threshold breach."""

    sensor: str
    unit: str
    current_value: float | None = None
    slope_per_hour: float
    r_squared: float
    target_threshold: float | None = None
    threshold_type: str | None = None
    hours_to_critical: float | None = None
    status: TrendStatus


class AssetHealthResponse(BaseModel):
    """Executive 0-100% Asset Health Index with penalty breakdown and Time-to-Threshold projections."""

    asset_code: str
    window_hours: int
    health_score: float = Field(..., ge=0.0, le=100.0)
    status: HealthStatus
    drift_status: DriftStatus | None = None
    recent_alert_count: int
    penalties: dict[str, float]
    time_to_threshold: list[TimeToThresholdItem]
