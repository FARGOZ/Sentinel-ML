"""Unit and API tests for Asset Health Index (0-100%) and Time-to-Threshold projections."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from src.api.main import app
from src.core import config as core_config
from src.core.config import load_asset_config
from src.core.database import Base, build_engine, get_db
from src.ml.health import compute_asset_health_index, estimate_time_to_threshold


def test_time_to_threshold_detects_linear_drift_accurately() -> None:
    cfg = load_asset_config("configs/assets/pump_industrial.yaml")
    t0 = datetime(2026, 12, 17, 0, 0, tzinfo=timezone.utc)

    # 13 points over 1 hour: vibration_rms rises linearly at +0.5 mm/s per hour from 3.6 -> 4.1
    # crit_high = 7.1 -> remaining = 3.0 mm/s / 0.5 (mm/s/h) = 6.0 hours
    rows = [
        {
            "timestamp": t0 + timedelta(minutes=5 * i),
            "temperature": 54.0,
            "vibration_rms": 3.6 + 0.5 * (i * 5.0 / 60.0),
            "pressure": 4.8,
        }
        for i in range(13)
    ]
    df = pd.DataFrame(rows)
    ttt = estimate_time_to_threshold(df, cfg)
    vib = next(item for item in ttt if item["sensor"] == "vibration_rms")

    assert vib["status"] == "APPROACHING"
    assert vib["threshold_type"] == "crit_high"
    assert vib["r_squared"] > 0.99
    assert abs(vib["hours_to_critical"] - 6.0) < 0.05

    temp = next(item for item in ttt if item["sensor"] == "temperature")
    assert temp["status"] == "STABLE"
    assert temp["hours_to_critical"] is None


def test_health_index_scoring_penalties_and_status() -> None:
    healthy = compute_asset_health_index([], "STABLE", [{"status": "STABLE", "hours_to_critical": None}])
    assert healthy["health_score"] == 100.0
    assert healthy["status"] == "HEALTHY"

    degraded = compute_asset_health_index(
        recent_alerts=[
            {"alert_type": "SENSOR_HEALTH", "severity": "HIGH", "anomaly_score": 1.0},
            {"alert_type": "THRESHOLD", "severity": "HIGH", "anomaly_score": 0.95},
            {"alert_type": "ML_ANOMALY", "severity": "HIGH", "anomaly_score": 0.90},
        ],
        drift_status="SEVERE_DRIFT",
        ttt_items=[{"status": "APPROACHING", "hours_to_critical": 5.0}],
    )
    assert degraded["health_score"] < 40.0
    assert degraded["status"] in ("WARNING", "CRITICAL")
    assert degraded["penalties"]["sensor_health"] == 15.0
    assert degraded["penalties"]["hard_thresholds"] == 20.0
    assert degraded["penalties"]["data_drift"] == 10.0
    assert degraded["penalties"]["trend_urgency"] == 10.0


def test_health_index_api_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "test_hi.db"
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

    try:
        with TestClient(app) as client:
            t0 = datetime(2026, 12, 17, 6, 0, tzinfo=timezone.utc)
            records = [
                {
                    "asset_code": "PUMP-01",
                    "timestamp": (t0 + timedelta(minutes=5 * i)).isoformat(),
                    "readings": {
                        "temperature": 54.0,
                        "vibration_rms": round(2.5 + 0.12 * i, 3),
                        "pressure": 4.8,
                    },
                }
                for i in range(12)
            ]
            r_batch = client.post("/api/v1/predict/batch", json={"asset_code": "PUMP-01", "records": records})
            assert r_batch.status_code == 200

            r_hi = client.get("/api/v1/assets/PUMP-01/health-index", params={"window_hours": 6})
            assert r_hi.status_code == 200
            body = r_hi.json()
            assert body["asset_code"] == "PUMP-01"
            assert 0.0 <= body["health_score"] <= 100.0
            vib = next(item for item in body["time_to_threshold"] if item["sensor"] == "vibration_rms")
            assert vib["status"] == "APPROACHING"
            assert vib["hours_to_critical"] is not None
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()
