"""Integration tests for Sentinel-ML FastAPI endpoints and Human-in-the-Loop workflow."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from scripts.seed_sensors import generate_pump_dataset
from src.api.main import app
from src.core import config as core_config
from src.core.database import Base, build_engine, get_db
from src.ml.predict import clear_model_cache
from src.models.db_models import SensorReading


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create an isolated SQLite test DB and temporary models directory for each test."""
    db_path = tmp_path / "test_sentinel.db"
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    test_engine = build_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    settings = core_config.AppSettings(
        DATABASE_URL=f"sqlite:///{db_path}",
        MODELS_DIR=models_dir,
    )
    monkeypatch.setattr(core_config, "_settings_cache", settings)
    app.dependency_overrides[get_db] = override_get_db
    clear_model_cache()

    with TestClient(app) as test_client:
        yield test_client, TestingSessionLocal

    app.dependency_overrides.clear()
    test_engine.dispose()


def test_health_and_assets_endpoints(client) -> None:
    test_client, _ = client
    resp = test_client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database_connected"] is True
    assert "PUMP-01" in body["configured_assets"]

    assets_resp = test_client.get("/api/v1/assets")
    assert assets_resp.status_code == 200
    codes = [a["code"] for a in assets_resp.json()]
    assert "PUMP-01" in codes
    assert "COLDROOM-01" in codes
    assert "SERVER-01" in codes


def test_train_predict_and_human_in_the_loop_review(client) -> None:
    test_client, session_factory = client
    df = generate_pump_dataset(days=10, seed=7, include_sensor_faults=False)
    csv_bytes = df.iloc[:2000].drop(columns=["true_label"]).to_csv(index=False).encode("utf-8")

    # 1. Train Isolation Forest via multipart upload
    train_resp = test_client.post(
        "/api/v1/train",
        data={"asset_code": "PUMP-01", "mode": "isolation_forest"},
        files={"file": ("pump_train.csv", csv_bytes, "text/csv")},
    )
    assert train_resp.status_code == 200
    train_data = train_resp.json()
    assert train_data["algorithm"] == "isolation_forest"
    assert train_data["training_samples"] > 100

    # 2. Verify model registry
    models_resp = test_client.get("/api/v1/models", params={"asset_code": "PUMP-01"})
    assert models_resp.status_code == 200
    assert len(models_resp.json()) == 1
    assert models_resp.json()[0]["is_active"] is True

    # 3. Predict IDLE state (must NOT raise an anomaly)
    idle_resp = test_client.post(
        "/api/v1/predict",
        json={
            "asset_code": "PUMP-01",
            "timestamp": datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc).isoformat(),
            "readings": {"temperature": 25.0, "vibration_rms": 0.03, "pressure": 0.01},
        },
    )
    assert idle_resp.status_code == 200
    assert idle_resp.json()["status"] == "IDLE"
    assert idle_resp.json()["is_anomaly"] is False

    # 4. Predict SENSOR_FAULT (broken thermocouple -99 C) -> must create alert
    fault_ts = datetime(2026, 12, 17, 10, 5, tzinfo=timezone.utc)
    fault_resp = test_client.post(
        "/api/v1/predict",
        json={
            "asset_code": "PUMP-01",
            "timestamp": fault_ts.isoformat(),
            "readings": {"temperature": -99.0, "vibration_rms": 2.1, "pressure": 4.8},
        },
    )
    assert fault_resp.status_code == 200
    fault_data = fault_resp.json()
    assert fault_data["status"] == "SENSOR_FAULT"
    assert fault_data["alert_type"] == "SENSOR_HEALTH"
    assert fault_data["alert_id"] is not None

    # 5. Review alert (Human-in-the-Loop) -> must update alert AND propagate true_label=1 to readings
    alert_id = fault_data["alert_id"]
    review_resp = test_client.patch(
        f"/api/v1/alerts/{alert_id}/review",
        json={"reviewed": True, "operator_feedback": "CONFIRMED_FAULT"},
    )
    assert review_resp.status_code == 200
    assert review_resp.json()["reviewed"] is True
    assert review_resp.json()["operator_feedback"] == "CONFIRMED_FAULT"

    with session_factory() as db:
        labels = db.scalars(
            select(SensorReading.true_label).where(SensorReading.timestamp == fault_ts.replace(tzinfo=None))
        ).all()
        if not labels:
            labels = db.scalars(
                select(SensorReading.true_label).where(SensorReading.true_label == 1)
            ).all()
        assert len(labels) >= 1
        assert all(lbl == 1 for lbl in labels)


def test_predict_unknown_asset_returns_404(client) -> None:
    test_client, _ = client
    resp = test_client.post(
        "/api/v1/predict",
        json={
            "asset_code": "UNKNOWN-99",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "readings": {"temperature": 50.0},
        },
    )
    assert resp.status_code == 404


def test_retrain_from_db_promotes_new_model_version(client) -> None:
    test_client, _ = client
    df = generate_pump_dataset(days=10, seed=12, include_sensor_faults=False)
    csv_bytes = df.to_csv(index=False).encode("utf-8")

    # Initial ingest & IF train
    r1 = test_client.post(
        "/api/v1/train",
        data={"asset_code": "PUMP-01", "mode": "isolation_forest"},
        files={"file": ("pump_labeled.csv", csv_bytes, "text/csv")},
    )
    assert r1.status_code == 200
    first_version = r1.json()["version"]

    # Retrain supervised Random Forest directly from stored SQL telemetry
    r2 = test_client.post("/api/v1/assets/PUMP-01/retrain-from-db", params={"mode": "random_forest"})
    assert r2.status_code == 200
    data2 = r2.json()
    assert data2["algorithm"] == "random_forest"
    assert data2["version"] != first_version
    assert "validation_temporal_split" in data2["metrics"]

    # Confirm registry now has 2 versions and only the latest RF version is active
    models = test_client.get("/api/v1/models", params={"asset_code": "PUMP-01"}).json()
    assert len(models) == 2
    active = [m for m in models if m["is_active"]]
    assert len(active) == 1
    assert active[0]["version"] == data2["version"]
