"""Tests for Prometheus /metrics exposition and structured JSON logging."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from src.api.main import app
from src.core import config as core_config
from src.core.database import Base, build_engine, get_db
from src.core.logging_config import JsonLogFormatter
from src.core.metrics import metrics_registry


def test_json_log_formatter_emits_valid_json() -> None:
    formatter = JsonLogFormatter()
    record = logging.LogRecord(
        name="sentinel.test",
        level=logging.WARNING,
        pathname=__file__,
        lineno=10,
        msg="Sensor %s out of range",
        args=("temperature",),
        exc_info=None,
    )
    rendered = formatter.format(record)
    parsed = json.loads(rendered)
    assert parsed["level"] == "WARNING"
    assert parsed["logger"] == "sentinel.test"
    assert parsed["message"] == "Sensor temperature out of range"
    assert "timestamp" in parsed


def test_prometheus_metrics_endpoint_tracks_predictions_and_alerts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "test_metrics.db"
    test_engine = build_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    settings = core_config.AppSettings(DATABASE_URL=f"sqlite:///{db_path}")
    monkeypatch.setattr(core_config, "_settings_cache", settings)
    app.dependency_overrides[get_db] = override_get_db
    metrics_registry.reset()

    try:
        with TestClient(app) as client:
            # Trigger a SENSOR_FAULT prediction to increment both prediction and alert counters
            r_pred = client.post(
                "/api/v1/predict",
                json={
                    "asset_code": "PUMP-01",
                    "timestamp": datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc).isoformat(),
                    "readings": {"temperature": -99.0, "vibration_rms": 2.0, "pressure": 4.8},
                },
            )
            assert r_pred.status_code == 200

            r_metrics = client.get("/metrics")
            assert r_metrics.status_code == 200
            assert "text/plain" in r_metrics.headers["content-type"]
            body = r_metrics.text
            assert 'sentinel_predictions_total{asset_code="PUMP-01",status="SENSOR_FAULT"} 1' in body
            assert 'sentinel_alerts_total{asset_code="PUMP-01",alert_type="SENSOR_HEALTH",severity="HIGH"} 1' in body
            assert "sentinel_prediction_latency_seconds_count 1" in body
            assert "sentinel_db_alerts_total 1" in body
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()
