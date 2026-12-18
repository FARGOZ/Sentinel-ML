"""Sentinel-ML FastAPI REST API — sole owner of SQL persistence and the 2-layer ML engine."""

from __future__ import annotations

import io
import json
import logging
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import yaml
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse
from sqlalchemy import desc, func, select, text
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from src import __version__
from src.core.config import (
    AssetConfig,
    get_asset_config_by_code,
    get_settings,
    load_all_asset_configs,
    parse_asset_config_yaml,
)
from src.core.database import SessionLocal, get_db, init_db
from src.core.logging_config import configure_logging
from src.core.metrics import metrics_registry
from src.core.notifications import dispatch_alert_webhook
from src.core.reporting import render_executive_report_html
from src.core.security import verify_admin_key, verify_ingest_key
from src.ml.drift import evaluate_drift
from src.ml.health import compute_asset_health_index, estimate_time_to_threshold
from src.ml.predict import load_model_bundle, predict_single
from src.ml.preprocess import (
    classify_sensor_quality,
    normalize_telemetry_dataframe,
    prepare_ml_dataframe,
)
from src.ml.train import register_model_version, train_model
from src.models.db_models import AnomalyAlert, Asset, ModelVersion, SensorReading
from src.models.schemas import (
    AlertResponse,
    AlertReviewRequest,
    AssetHealthResponse,
    AssetSummary,
    BatchPredictRequest,
    DriftReportResponse,
    HealthResponse,
    ModelVersionResponse,
    PredictRequest,
    PredictResponse,
    RootCauseItem,
    SensorDriftItem,
    TimeToThresholdItem,
    TrainResponse,
)


def _sync_configured_assets(db: Session) -> None:
    """Ensure every YAML asset in configs/assets/ has a corresponding row in the assets table."""
    configs = load_all_asset_configs()
    for code, cfg in configs.items():
        existing = db.scalar(select(Asset).where(Asset.code == code))
        if existing is None:
            db.add(
                Asset(
                    code=cfg.asset.code,
                    equipment_type=cfg.asset.equipment_type,
                    description=cfg.asset.description,
                    is_active=True,
                )
            )
    db.commit()


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    configure_logging(level=settings.log_level, log_format=settings.log_format)
    if not settings.api_key:
        logger.warning(
            "Sentinel-ML starting WITHOUT API_KEY authentication (local Plug & Play mode). "
            "Set API_KEY and INGEST_API_KEY in .env before exposing to a network."
        )
    init_db()
    with SessionLocal() as db:
        _sync_configured_assets(db)
    yield


app = FastAPI(
    title="Sentinel-ML API",
    description="Open-source, YAML-configurable time-series monitoring and predictive anomaly detection API.",
    version=__version__,
    lifespan=lifespan,
)

_cors_origins = [o.strip() for o in get_settings().cors_origins.split(",") if o.strip()]
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Content-Type", "X-API-Key"],
    )


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.endswith("/report"):
        response.headers["Content-Security-Policy"] = "default-src 'none'; style-src 'unsafe-inline'"
    return response


def _get_or_create_asset(db: Session, cfg: AssetConfig) -> Asset:
    asset = db.scalar(select(Asset).where(Asset.code == cfg.asset.code))
    if asset is None:
        asset = Asset(
            code=cfg.asset.code,
            equipment_type=cfg.asset.equipment_type,
            description=cfg.asset.description,
            is_active=True,
        )
        db.add(asset)
        db.commit()
        db.refresh(asset)
    return asset


def _get_active_model(db: Session, asset_id: int) -> ModelVersion | None:
    return db.scalar(
        select(ModelVersion)
        .where(ModelVersion.asset_id == asset_id, ModelVersion.is_active.is_(True))
        .order_by(desc(ModelVersion.trained_at))
    )


def _extract_artifact_sha256(model_version: ModelVersion | None) -> str | None:
    if model_version is None or not model_version.calibration_json:
        return None
    try:
        cal = json.loads(model_version.calibration_json)
        val = cal.get("artifact_sha256")
        return str(val) if val else None
    except Exception:
        return None


def _persist_wide_dataframe(db: Session, asset: Asset, df: pd.DataFrame, cfg: AssetConfig) -> int:
    """Persist normalized wide sensor DataFrame into sensor_readings ignoring exact duplicates."""
    sensor_map = {s.name: s for s in cfg.sensors}
    rows_to_insert: list[dict[str, Any]] = []
    has_label = "true_label" in df.columns

    for rec in df.to_dict(orient="records"):
        ts = pd.Timestamp(rec["timestamp"]).to_pydatetime()
        label_val = int(rec["true_label"]) if has_label and pd.notna(rec["true_label"]) else None
        for sensor_name, sensor_cfg in sensor_map.items():
            raw_val = rec.get(sensor_name)
            val = None if pd.isna(raw_val) else float(raw_val)
            rows_to_insert.append(
                {
                    "asset_id": asset.id,
                    "timestamp": ts,
                    "sensor": sensor_name,
                    "value": val,
                    "unit": sensor_cfg.unit,
                    "true_label": label_val,
                    "quality_flag": classify_sensor_quality(val, sensor_cfg),
                }
            )

    if not rows_to_insert:
        return 0

    dialect = db.bind.dialect.name if db.bind is not None else "sqlite"
    if dialect == "sqlite":
        # Batch insert with ON CONFLICT DO NOTHING for speed and idempotency
        chunk_size = 1000
        for i in range(0, len(rows_to_insert), chunk_size):
            stmt = sqlite_insert(SensorReading).values(rows_to_insert[i : i + chunk_size])
            stmt = stmt.on_conflict_do_nothing(index_elements=["asset_id", "timestamp", "sensor"])
            db.execute(stmt)
        db.commit()
    else:
        for row in rows_to_insert:
            exists = db.scalar(
                select(SensorReading.id).where(
                    SensorReading.asset_id == row["asset_id"],
                    SensorReading.timestamp == row["timestamp"],
                    SensorReading.sensor == row["sensor"],
                )
            )
            if exists is None:
                db.add(SensorReading(**row))
        db.commit()

    return len(df)


def _fetch_recent_window_df(
    db: Session,
    asset_id: int,
    reference_ts: datetime,
    cfg: AssetConfig,
) -> pd.DataFrame:
    """Fetch recent sensor readings from SQL pivoted wide for rolling feature computation."""
    ref_utc = pd.Timestamp(reference_ts)
    if ref_utc.tzinfo is None:
        ref_utc = ref_utc.tz_localize("UTC")
    else:
        ref_utc = ref_utc.tz_convert("UTC")

    lookback_min = max(
        cfg.features.long_window_minutes or cfg.features.short_window_minutes,
        cfg.sampling.startup_grace_minutes,
        cfg.sampling.max_gap_minutes,
    ) * 2
    cutoff = (ref_utc - timedelta(minutes=lookback_min)).to_pydatetime()

    rows = db.execute(
        select(SensorReading.timestamp, SensorReading.sensor, SensorReading.value)
        .where(
            SensorReading.asset_id == asset_id,
            SensorReading.timestamp >= cutoff,
            SensorReading.timestamp < ref_utc.to_pydatetime(),
        )
        .order_by(SensorReading.timestamp)
    ).all()

    if not rows:
        return pd.DataFrame()

    long_df = pd.DataFrame(rows, columns=["timestamp", "sensor", "value"])
    wide = long_df.pivot_table(index="timestamp", columns="sensor", values="value", aggfunc="last").reset_index()
    wide.columns.name = None
    for sensor in cfg.sensor_names:
        if sensor not in wide.columns:
            wide[sensor] = None
    return wide.sort_values("timestamp").reset_index(drop=True)


def _serialize_alert(alert: AnomalyAlert, asset_code: str, model_version: str | None) -> AlertResponse:
    causes = [RootCauseItem.model_validate(item) for item in json.loads(alert.root_causes_json)]
    return AlertResponse(
        id=alert.id,
        asset_code=asset_code,
        model_version=model_version,
        timestamp=alert.timestamp,
        alert_type=alert.alert_type,  # type: ignore[arg-type]
        anomaly_score=alert.anomaly_score,
        severity=alert.severity,  # type: ignore[arg-type]
        message=alert.message,
        root_causes=causes,
        reviewed=alert.reviewed,
        operator_feedback=alert.operator_feedback,  # type: ignore[arg-type]
        created_at=alert.created_at,
    )


@app.get("/api/v1/health", response_model=HealthResponse, tags=["System"])
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    """Verify API availability, database connectivity, and active model per asset."""
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    configs = load_all_asset_configs()
    active_models: dict[str, str] = {}
    if db_ok:
        assets = db.scalars(select(Asset)).all()
        for asset in assets:
            mv = _get_active_model(db, asset.id)
            if mv is not None:
                active_models[asset.code] = mv.version

    return HealthResponse(
        status="ok",
        version=__version__,
        database_connected=db_ok,
        configured_assets=sorted(configs.keys()),
        active_models=active_models,
    )


@app.get("/metrics", response_class=PlainTextResponse, tags=["System"], dependencies=[Depends(verify_admin_key)])
def prometheus_metrics(db: Session = Depends(get_db)) -> PlainTextResponse:
    """Expose Prometheus 0.0.4 operational and ML metrics for Grafana scraping."""
    db_assets = int(db.scalar(select(func.count(Asset.id))) or 0)
    db_alerts = int(db.scalar(select(func.count(AnomalyAlert.id))) or 0)
    db_active_models = int(
        db.scalar(select(func.count(ModelVersion.id)).where(ModelVersion.is_active.is_(True))) or 0
    )
    body = metrics_registry.render_prometheus(
        db_assets=db_assets,
        db_alerts=db_alerts,
        db_active_models=db_active_models,
    )
    return PlainTextResponse(content=body, media_type="text/plain; version=0.0.4; charset=utf-8")


@app.get("/api/v1/assets", response_model=list[AssetSummary], tags=["Assets"], dependencies=[Depends(verify_admin_key)])
def list_assets(db: Session = Depends(get_db)) -> list[AssetSummary]:
    """List all YAML-configured assets and their currently active model versions."""
    configs = load_all_asset_configs()
    summaries: list[AssetSummary] = []
    for code, cfg in sorted(configs.items()):
        asset = db.scalar(select(Asset).where(Asset.code == code))
        active_ver = None
        if asset is not None:
            mv = _get_active_model(db, asset.id)
            if mv is not None:
                active_ver = mv.version
        summaries.append(
            AssetSummary(
                code=cfg.asset.code,
                equipment_type=cfg.asset.equipment_type,
                description=cfg.asset.description,
                sensors=cfg.sensor_names,
                model_mode=cfg.model.mode,
                active_model_version=active_ver,
            )
        )
    return summaries


@app.post(
    "/api/v1/assets",
    response_model=AssetSummary,
    status_code=201,
    tags=["Assets"],
    dependencies=[Depends(verify_admin_key)],
)
def create_asset_config(
    cfg: AssetConfig,
    db: Session = Depends(get_db),
) -> AssetSummary:
    """Validate and save a new asset YAML configuration (No-Code Asset Builder)."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", cfg.asset.code).strip("_").lower()
    if not slug:
        raise HTTPException(status_code=422, detail="Asset code must contain alphanumeric characters.")

    config_dir = get_settings().asset_config_dir
    config_dir.mkdir(parents=True, exist_ok=True)
    target_path = config_dir / f"{slug}.yaml"

    # Dump validated model cleanly using YAML lists (not Python tuples)
    raw_dict = json.loads(cfg.model_dump_json())
    target_path.write_text(yaml.safe_dump(raw_dict, sort_keys=False, allow_unicode=True), encoding="utf-8")

    asset = _get_or_create_asset(db, cfg)
    asset.equipment_type = cfg.asset.equipment_type
    asset.description = cfg.asset.description
    db.commit()

    mv = _get_active_model(db, asset.id)
    return AssetSummary(
        code=cfg.asset.code,
        equipment_type=cfg.asset.equipment_type,
        description=cfg.asset.description,
        sensors=cfg.sensor_names,
        model_mode=cfg.model.mode,
        active_model_version=mv.version if mv else None,
    )


@app.get("/api/v1/assets/{asset_code}/readings", tags=["Assets"], dependencies=[Depends(verify_admin_key)])
def get_asset_readings(
    asset_code: str,
    limit: int = Query(default=500, ge=1, le=5000),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """Return recent sensor readings in wide JSON format for interactive dashboard plotting."""
    asset = db.scalar(select(Asset).where(Asset.code == asset_code))
    if asset is None:
        raise HTTPException(status_code=404, detail=f"Asset '{asset_code}' not found.")

    ts_subq = (
        select(SensorReading.timestamp)
        .where(SensorReading.asset_id == asset.id)
        .distinct()
        .order_by(desc(SensorReading.timestamp))
        .limit(limit)
        .subquery()
    )
    rows = db.execute(
        select(SensorReading.timestamp, SensorReading.sensor, SensorReading.value, SensorReading.quality_flag)
        .where(
            SensorReading.asset_id == asset.id,
            SensorReading.timestamp.in_(select(ts_subq.c.timestamp)),
        )
        .order_by(SensorReading.timestamp)
    ).all()

    if not rows:
        return []

    by_ts: dict[datetime, dict[str, Any]] = {}
    for ts, sensor, val, qflag in rows:
        rec = by_ts.setdefault(ts, {"timestamp": ts.isoformat(), "quality_flag": "OK"})
        rec[sensor] = val
        if qflag != "OK":
            rec["quality_flag"] = qflag

    return [by_ts[k] for k in sorted(by_ts.keys())]


@app.post("/api/v1/train", response_model=TrainResponse, tags=["ML"], dependencies=[Depends(verify_admin_key)])
async def train_endpoint(
    file: UploadFile = File(..., description="Historical telemetry CSV file."),
    asset_code: str | None = Form(default=None, description="Configured asset code (e.g. PUMP-01)."),
    mode: str | None = Form(default=None, description="Optional override: isolation_forest | random_forest."),
    config_yaml: UploadFile | None = File(default=None, description="Optional custom asset YAML."),
    db: Session = Depends(get_db),
) -> TrainResponse:
    """Ingest a historical CSV (size-capped), train a new model in a threadpool, and promote it."""
    settings = get_settings()
    max_bytes = settings.max_upload_mb * 1024 * 1024

    if config_yaml is not None:
        raw_yaml_bytes = await config_yaml.read(1024 * 1024 + 1)
        if len(raw_yaml_bytes) > 1024 * 1024:
            raise HTTPException(status_code=413, detail="YAML configuration exceeds 1 MB limit.")
        try:
            cfg = parse_asset_config_yaml(raw_yaml_bytes.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid YAML configuration: {exc}") from exc
    elif asset_code:
        cfg = get_asset_config_by_code(asset_code)
        if cfg is None:
            raise HTTPException(status_code=404, detail=f"Asset config '{asset_code}' not found.")
    else:
        raise HTTPException(status_code=422, detail="Provide either 'asset_code' or 'config_yaml'.")

    raw_csv = await file.read(max_bytes + 1)
    if len(raw_csv) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"CSV upload exceeds maximum allowed size of {settings.max_upload_mb} MB.",
        )

    def _parse_and_normalize() -> pd.DataFrame:
        df = pd.read_csv(io.BytesIO(raw_csv))
        return normalize_telemetry_dataframe(df, cfg)

    try:
        normalized = await run_in_threadpool(_parse_and_normalize)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid telemetry CSV: {exc}") from exc

    asset = _get_or_create_asset(db, cfg)
    _persist_wide_dataframe(db, asset, normalized, cfg)

    try:
        result = await run_in_threadpool(
            train_model,
            normalized,
            cfg,
            settings.models_dir,
            mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    mv = register_model_version(db, asset, result)
    metrics_registry.record_training(cfg.asset.code, mv.algorithm)
    return TrainResponse(
        asset_code=cfg.asset.code,
        model_id=mv.id,
        model_name=mv.model_name,
        algorithm=mv.algorithm,
        version=mv.version,
        schema_hash=mv.schema_hash,
        rows_ingested=result.rows_ingested,
        training_samples=result.training_samples,
        feature_count=len(result.feature_names),
        metrics=result.metrics,
        artifact_path=mv.artifact_path,
        trained_at=mv.trained_at,
    )


@app.post("/api/v1/assets/{asset_code}/retrain-from-db", response_model=TrainResponse, tags=["ML"], dependencies=[Depends(verify_admin_key)])
def retrain_from_db_endpoint(
    asset_code: str,
    mode: str | None = Query(default=None, description="Optional override: isolation_forest | random_forest."),
    db: Session = Depends(get_db),
) -> TrainResponse:
    """Retrain and promote a new model version directly from stored SQL telemetry and operator feedback."""
    settings = get_settings()
    cfg = get_asset_config_by_code(asset_code)
    if cfg is None:
        raise HTTPException(status_code=404, detail=f"Asset config '{asset_code}' not found.")

    asset = db.scalar(select(Asset).where(Asset.code == asset_code))
    if asset is None:
        raise HTTPException(status_code=404, detail=f"Asset '{asset_code}' has no stored telemetry yet.")

    rows = db.execute(
        select(
            SensorReading.timestamp,
            SensorReading.sensor,
            SensorReading.value,
            SensorReading.true_label,
        )
        .where(SensorReading.asset_id == asset.id)
        .order_by(desc(SensorReading.timestamp))
        .limit(settings.max_retrain_rows)
    ).all()
    rows.reverse()

    if not rows:
        raise HTTPException(status_code=422, detail=f"No telemetry stored in database for '{asset_code}'.")

    long_df = pd.DataFrame(rows, columns=["timestamp", "sensor", "value", "true_label"])
    wide = long_df.pivot_table(index="timestamp", columns="sensor", values="value", aggfunc="last").reset_index()
    wide.columns.name = None

    labels_by_ts = long_df.groupby("timestamp")["true_label"].max().reset_index()
    wide = wide.merge(labels_by_ts, on="timestamp", how="left")

    # Fill unlabeled rows as 0 when training supervised Random Forest from sparse operator feedback
    chosen_mode = mode or cfg.model.mode
    if chosen_mode == "random_forest" and wide["true_label"].notna().any():
        if (wide["true_label"] == 1).any() and not (wide["true_label"] == 0).any():
            wide["true_label"] = wide["true_label"].fillna(0)

    try:
        normalized = normalize_telemetry_dataframe(wide, cfg)
        result = train_model(
            normalized,
            cfg,
            models_dir=get_settings().models_dir,
            mode_override=chosen_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    mv = register_model_version(db, asset, result)
    metrics_registry.record_training(cfg.asset.code, mv.algorithm)
    return TrainResponse(
        asset_code=cfg.asset.code,
        model_id=mv.id,
        model_name=mv.model_name,
        algorithm=mv.algorithm,
        version=mv.version,
        schema_hash=mv.schema_hash,
        rows_ingested=result.rows_ingested,
        training_samples=result.training_samples,
        feature_count=len(result.feature_names),
        metrics=result.metrics,
        artifact_path=mv.artifact_path,
        trained_at=mv.trained_at,
    )


def _execute_single_prediction(
    req: PredictRequest,
    cfg: AssetConfig,
    asset: Asset,
    active_model: ModelVersion | None,
    db: Session,
) -> PredictResponse:
    t0 = time.perf_counter()
    recent_df = _fetch_recent_window_df(db, asset.id, req.timestamp, cfg)

    if req.persist:
        row_dict = {"timestamp": req.timestamp, **{s: req.readings.get(s) for s in cfg.sensor_names}}
        single_df = normalize_telemetry_dataframe(pd.DataFrame([row_dict]), cfg)
        _persist_wide_dataframe(db, asset, single_df, cfg)

    try:
        outcome = predict_single(
            timestamp=req.timestamp,
            readings=req.readings,
            recent_history=recent_df,
            config=cfg,
            artifact_path=active_model.artifact_path if active_model else None,
            allowed_models_dir=get_settings().models_dir,
            expected_sha256=_extract_artifact_sha256(active_model),
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    alert_id: int | None = None
    if outcome.is_anomaly and outcome.alert_type and outcome.severity:
        alert = AnomalyAlert(
            asset_id=asset.id,
            model_id=active_model.id if (active_model and outcome.alert_type == "ML_ANOMALY") else None,
            timestamp=outcome.timestamp,
            alert_type=outcome.alert_type,
            anomaly_score=outcome.anomaly_score,
            severity=outcome.severity,
            message=outcome.message,
            root_causes_json=json.dumps(outcome.root_causes),
            reviewed=False,
            operator_feedback="PENDING",
        )
        db.add(alert)
        db.commit()
        db.refresh(alert)
        alert_id = alert.id
        metrics_registry.record_alert(outcome.asset_code, outcome.alert_type, outcome.severity)

        dispatch_alert_webhook(
            notif_cfg=cfg.notifications,
            asset_code=outcome.asset_code,
            alert_type=outcome.alert_type,
            severity=outcome.severity,
            anomaly_score=outcome.anomaly_score,
            message=outcome.message,
            root_causes=outcome.root_causes,
            timestamp_iso=outcome.timestamp.isoformat(),
        )

    metrics_registry.record_prediction(outcome.asset_code, outcome.status, time.perf_counter() - t0)
    return PredictResponse(
        asset_code=outcome.asset_code,
        timestamp=outcome.timestamp,
        status=outcome.status,  # type: ignore[arg-type]
        model_version=outcome.model_version,
        is_anomaly=outcome.is_anomaly,
        alert_type=outcome.alert_type,  # type: ignore[arg-type]
        anomaly_score=outcome.anomaly_score,
        severity=outcome.severity,  # type: ignore[arg-type]
        message=outcome.message,
        root_causes=[RootCauseItem.model_validate(rc) for rc in outcome.root_causes],
        alert_id=alert_id,
    )


@app.post("/api/v1/predict", response_model=PredictResponse, tags=["ML"], dependencies=[Depends(verify_ingest_key)])
def predict_endpoint(req: PredictRequest, db: Session = Depends(get_db)) -> PredictResponse:
    """Evaluate a single timestamped telemetry reading using 2-layer detection + SHAP explainability."""
    cfg = get_asset_config_by_code(req.asset_code)
    if cfg is None:
        raise HTTPException(status_code=404, detail=f"Asset config '{req.asset_code}' not found.")

    asset = _get_or_create_asset(db, cfg)
    active_model = _get_active_model(db, asset.id)
    return _execute_single_prediction(req, cfg, asset, active_model, db)


@app.post("/api/v1/predict/batch", response_model=list[PredictResponse], tags=["ML"], dependencies=[Depends(verify_ingest_key)])
def predict_batch_endpoint(req: BatchPredictRequest, db: Session = Depends(get_db)) -> list[PredictResponse]:
    """Evaluate a chronological batch of telemetry readings for one asset."""
    cfg = get_asset_config_by_code(req.asset_code)
    if cfg is None:
        raise HTTPException(status_code=404, detail=f"Asset config '{req.asset_code}' not found.")

    asset = _get_or_create_asset(db, cfg)
    active_model = _get_active_model(db, asset.id)
    ordered = sorted(req.records, key=lambda r: r.timestamp)
    return [_execute_single_prediction(item, cfg, asset, active_model, db) for item in ordered]


@app.get("/api/v1/alerts", response_model=list[AlertResponse], tags=["Alerts"], dependencies=[Depends(verify_admin_key)])
def list_alerts(
    asset_code: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    alert_type: str | None = Query(default=None),
    reviewed: bool | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[AlertResponse]:
    """List recorded alerts with optional filtering by asset, severity, type, and review status."""
    stmt = select(AnomalyAlert).order_by(desc(AnomalyAlert.timestamp)).limit(limit).offset(offset)
    if asset_code:
        asset = db.scalar(select(Asset).where(Asset.code == asset_code))
        if asset is None:
            return []
        stmt = stmt.where(AnomalyAlert.asset_id == asset.id)
    if severity:
        stmt = stmt.where(AnomalyAlert.severity == severity.upper())
    if alert_type:
        stmt = stmt.where(AnomalyAlert.alert_type == alert_type.upper())
    if reviewed is not None:
        stmt = stmt.where(AnomalyAlert.reviewed.is_(reviewed))

    alerts = db.scalars(stmt).all()
    results: list[AlertResponse] = []
    for a in alerts:
        a_code = a.asset.code if a.asset else "UNKNOWN"
        m_ver = a.model_version.version if a.model_version else None
        results.append(_serialize_alert(a, a_code, m_ver))
    return results


@app.patch("/api/v1/alerts/{alert_id}/review", response_model=AlertResponse, tags=["Alerts"], dependencies=[Depends(verify_admin_key)])
def review_alert(
    alert_id: int,
    payload: AlertReviewRequest,
    db: Session = Depends(get_db),
) -> AlertResponse:
    """Record operator review and Human-in-the-Loop feedback (propagating labels to sensor_readings)."""
    alert = db.get(AnomalyAlert, alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found.")

    alert.reviewed = payload.reviewed
    alert.operator_feedback = payload.operator_feedback

    # Human-in-the-Loop: propagate confirmed fault / false alarm back to sensor_readings.true_label
    if payload.operator_feedback in ("CONFIRMED_FAULT", "FALSE_ALARM"):
        label_val = 1 if payload.operator_feedback == "CONFIRMED_FAULT" else 0
        readings = db.scalars(
            select(SensorReading).where(
                SensorReading.asset_id == alert.asset_id,
                SensorReading.timestamp == alert.timestamp,
            )
        ).all()
        for r in readings:
            r.true_label = label_val

    db.commit()
    db.refresh(alert)
    return _serialize_alert(
        alert,
        alert.asset.code if alert.asset else "UNKNOWN",
        alert.model_version.version if alert.model_version else None,
    )


@app.get("/api/v1/models", response_model=list[ModelVersionResponse], tags=["MLOps"], dependencies=[Depends(verify_admin_key)])
def list_models(
    asset_code: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[ModelVersionResponse]:
    """Return chronological model registry history and evaluation metrics."""
    stmt = select(ModelVersion).order_by(desc(ModelVersion.trained_at))
    if asset_code:
        asset = db.scalar(select(Asset).where(Asset.code == asset_code))
        if asset is None:
            return []
        stmt = stmt.where(ModelVersion.asset_id == asset.id)

    models = db.scalars(stmt).all()
    return [
        ModelVersionResponse(
            id=m.id,
            asset_code=m.asset.code if m.asset else "UNKNOWN",
            model_name=m.model_name,
            algorithm=m.algorithm,
            version=m.version,
            is_active=m.is_active,
            schema_hash=m.schema_hash,
            metrics=json.loads(m.metrics_json),
            artifact_path=m.artifact_path,
            trained_at=m.trained_at,
        )
        for m in models
    ]


@app.get("/api/v1/assets/{asset_code}/drift", response_model=DriftReportResponse, tags=["MLOps"], dependencies=[Depends(verify_admin_key)])
def get_asset_drift(
    asset_code: str,
    window_hours: int = Query(default=24, ge=1, le=720),
    db: Session = Depends(get_db),
) -> DriftReportResponse:
    """Compute per-sensor PSI and KS-test data drift over the most recent telemetry window."""
    cfg = get_asset_config_by_code(asset_code)
    if cfg is None:
        raise HTTPException(status_code=404, detail=f"Asset config '{asset_code}' not found.")

    asset = db.scalar(select(Asset).where(Asset.code == asset_code))
    if asset is None:
        raise HTTPException(status_code=404, detail=f"Asset '{asset_code}' not found in database.")

    active_model = _get_active_model(db, asset.id)
    if active_model is None:
        raise HTTPException(status_code=404, detail=f"No active trained model found for '{asset_code}'.")

    cached = load_model_bundle(
        active_model.artifact_path,
        allowed_dir=get_settings().models_dir,
        expected_sha256=_extract_artifact_sha256(active_model),
    )
    reference_profile = cached.bundle.get("reference_profile")
    if not reference_profile:
        raise HTTPException(
            status_code=422,
            detail="Active model predates drift monitoring; retrain to generate reference distribution profile.",
        )

    latest_ts = db.scalar(
        select(SensorReading.timestamp)
        .where(SensorReading.asset_id == asset.id)
        .order_by(desc(SensorReading.timestamp))
        .limit(1)
    )
    if latest_ts is None:
        raise HTTPException(status_code=422, detail=f"No telemetry stored for '{asset_code}'.")

    cutoff = latest_ts - timedelta(hours=window_hours)
    rows = db.execute(
        select(SensorReading.timestamp, SensorReading.sensor, SensorReading.value)
        .where(
            SensorReading.asset_id == asset.id,
            SensorReading.timestamp >= cutoff,
        )
        .order_by(SensorReading.timestamp)
    ).all()

    long_df = pd.DataFrame(rows, columns=["timestamp", "sensor", "value"])
    wide = long_df.pivot_table(index="timestamp", columns="sensor", values="value", aggfunc="last").reset_index()
    wide.columns.name = None
    for s in cfg.sensor_names:
        if s not in wide.columns:
            wide[s] = None

    running_df, _ = prepare_ml_dataframe(wide, cfg)
    report = evaluate_drift(running_df, reference_profile, cfg)

    return DriftReportResponse(
        asset_code=asset_code,
        model_version=active_model.version,
        window_hours=window_hours,
        total_running_samples=int(len(running_df)),
        overall_status=report["overall_status"],
        retrain_recommended=report["retrain_recommended"],
        sensors=[SensorDriftItem.model_validate(item) for item in report["sensors"]],
    )


@app.post("/api/v1/assets/{asset_code}/test-webhook", tags=["Alerts"], dependencies=[Depends(verify_admin_key)])
def test_asset_webhook(asset_code: str) -> dict[str, Any]:
    """Send a synthetic test alert to the configured webhook for this asset (bypasses cooldown)."""
    cfg = get_asset_config_by_code(asset_code)
    if cfg is None:
        raise HTTPException(status_code=404, detail=f"Asset config '{asset_code}' not found.")

    result = dispatch_alert_webhook(
        notif_cfg=cfg.notifications,
        asset_code=cfg.asset.code,
        alert_type="ML_ANOMALY",
        severity="HIGH",
        anomaly_score=0.91,
        message="Test notification triggered via Sentinel-ML API.",
        root_causes=[{"sensor": cfg.sensor_names[0], "contribution_pct": 100.0}],
        timestamp_iso=datetime.now(timezone.utc).isoformat(),
        bypass_cooldown=True,
    )
    return {"asset_code": cfg.asset.code, **result}


@app.get(
    "/api/v1/assets/{asset_code}/health-index",
    response_model=AssetHealthResponse,
    tags=["MLOps"],
    dependencies=[Depends(verify_admin_key)],
)
def get_asset_health_index(
    asset_code: str,
    window_hours: int = Query(default=6, ge=1, le=168),
    db: Session = Depends(get_db),
) -> AssetHealthResponse:
    """Compute 0-100% Asset Health Index and linear Time-to-Threshold (RUL proxy) estimates."""
    cfg = get_asset_config_by_code(asset_code)
    if cfg is None:
        raise HTTPException(status_code=404, detail=f"Asset config '{asset_code}' not found.")

    asset = db.scalar(select(Asset).where(Asset.code == asset_code))
    if asset is None:
        return AssetHealthResponse(
            asset_code=asset_code,
            window_hours=window_hours,
            health_score=100.0,
            status="HEALTHY",
            drift_status=None,
            recent_alert_count=0,
            penalties={
                "sensor_health": 0.0,
                "hard_thresholds": 0.0,
                "ml_anomalies": 0.0,
                "data_drift": 0.0,
                "trend_urgency": 0.0,
            },
            time_to_threshold=[
                TimeToThresholdItem.model_validate(item)
                for item in estimate_time_to_threshold(pd.DataFrame(), cfg)
            ],
        )

    latest_ts = db.scalar(
        select(SensorReading.timestamp)
        .where(SensorReading.asset_id == asset.id)
        .order_by(desc(SensorReading.timestamp))
        .limit(1)
    )

    running_df = pd.DataFrame()
    recent_alerts: list[dict[str, Any]] = []
    drift_status: str | None = None

    if latest_ts is not None:
        cutoff = latest_ts - timedelta(hours=window_hours)
        rows = db.execute(
            select(SensorReading.timestamp, SensorReading.sensor, SensorReading.value)
            .where(SensorReading.asset_id == asset.id, SensorReading.timestamp >= cutoff)
            .order_by(SensorReading.timestamp)
        ).all()
        if rows:
            long_df = pd.DataFrame(rows, columns=["timestamp", "sensor", "value"])
            wide = long_df.pivot_table(index="timestamp", columns="sensor", values="value", aggfunc="last").reset_index()
            wide.columns.name = None
            for s in cfg.sensor_names:
                if s not in wide.columns:
                    wide[s] = None
            running_df, _ = prepare_ml_dataframe(wide, cfg)

        alert_rows = db.scalars(
            select(AnomalyAlert).where(
                AnomalyAlert.asset_id == asset.id,
                AnomalyAlert.timestamp >= cutoff,
            )
        ).all()
        recent_alerts = [
            {
                "alert_type": a.alert_type,
                "severity": a.severity,
                "anomaly_score": a.anomaly_score,
            }
            for a in alert_rows
        ]

        active_model = _get_active_model(db, asset.id)
        if active_model is not None and not running_df.empty:
            try:
                cached = load_model_bundle(
        active_model.artifact_path,
        allowed_dir=get_settings().models_dir,
        expected_sha256=_extract_artifact_sha256(active_model),
    )
                ref_profile = cached.bundle.get("reference_profile")
                if ref_profile:
                    drift_status = evaluate_drift(running_df, ref_profile, cfg)["overall_status"]
            except Exception:
                drift_status = None

    ttt_items = estimate_time_to_threshold(running_df, cfg)
    summary = compute_asset_health_index(recent_alerts, drift_status, ttt_items)

    return AssetHealthResponse(
        asset_code=asset_code,
        window_hours=window_hours,
        health_score=summary["health_score"],
        status=summary["status"],
        drift_status=drift_status,  # type: ignore[arg-type]
        recent_alert_count=len(recent_alerts),
        penalties=summary["penalties"],
        time_to_threshold=[TimeToThresholdItem.model_validate(item) for item in ttt_items],
    )


@app.get(
    "/api/v1/assets/{asset_code}/report",
    response_class=HTMLResponse,
    tags=["MLOps"],
    dependencies=[Depends(verify_admin_key)],
)
def get_asset_shift_report(
    asset_code: str,
    window_hours: int = Query(default=24, ge=1, le=720),
    lang: str = Query(default="en", pattern="^(en|es|EN|ES)$"),
    db: Session = Depends(get_db),
) -> HTMLResponse:
    """Generate a print-ready bilingual (EN/ES) HTML Executive Shift Report for an asset."""
    cfg = get_asset_config_by_code(asset_code)
    if cfg is None:
        raise HTTPException(status_code=404, detail=f"Asset config '{asset_code}' not found.")

    health_resp = get_asset_health_index(asset_code=asset_code, window_hours=min(window_hours, 168), db=db)

    asset = db.scalar(select(Asset).where(Asset.code == asset_code))
    active_ver: str | None = None
    drift_dict: dict[str, Any] | None = None
    serialized_alerts: list[dict[str, Any]] = []

    if asset is not None:
        mv = _get_active_model(db, asset.id)
        if mv is not None:
            active_ver = mv.version
            try:
                drift_resp = get_asset_drift(asset_code=asset_code, window_hours=window_hours, db=db)
                drift_dict = drift_resp.model_dump()
            except HTTPException:
                drift_dict = None

        alert_rows = db.scalars(
            select(AnomalyAlert)
            .where(AnomalyAlert.asset_id == asset.id)
            .order_by(desc(AnomalyAlert.timestamp))
            .limit(50)
        ).all()
        for a in alert_rows:
            serialized_alerts.append(
                {
                    "timestamp": a.timestamp.isoformat(),
                    "alert_type": a.alert_type,
                    "severity": a.severity,
                    "anomaly_score": a.anomaly_score,
                    "operator_feedback": a.operator_feedback,
                    "message": a.message,
                    "root_causes": json.loads(a.root_causes_json),
                }
            )

    html_content = render_executive_report_html(
        asset_code=cfg.asset.code,
        equipment_type=cfg.asset.equipment_type,
        active_model_version=active_ver,
        window_hours=window_hours,
        health_data=health_resp.model_dump(),
        drift_data=drift_dict,
        alerts=serialized_alerts,
        lang=lang.lower(),
    )
    return HTMLResponse(content=html_content)
