"""Unit and API integration tests for Data Drift monitoring (PSI & KS-test)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from scripts.seed_sensors import generate_pump_dataset
from src.api.main import app
from src.core import config as core_config
from src.core.config import load_asset_config
from src.core.database import Base, build_engine, get_db
from src.ml.drift import build_reference_profile, evaluate_drift
from src.ml.predict import clear_model_cache
from src.ml.preprocess import prepare_ml_dataframe


def test_drift_stable_vs_severe_shift() -> None:
    cfg = load_asset_config("configs/assets/pump_industrial.yaml")
    raw_df = generate_pump_dataset(days=7, seed=42, include_sensor_faults=False)
    clean_df, _ = prepare_ml_dataframe(raw_df, cfg)
    profile = build_reference_profile(clean_df, cfg)

    # Matching distribution over a full 72h load cycle (864 samples @ 5 min) -> STABLE
    stable_report = evaluate_drift(clean_df.iloc[:864], profile, cfg)
    assert stable_report["overall_status"] == "STABLE"
    assert stable_report["retrain_recommended"] is False

    # Shifted distribution (+12 C temperature, +2.0 mm/s vibration) -> SEVERE_DRIFT
    shifted = clean_df.iloc[:400].copy()
    shifted["temperature"] += 12.0
    shifted["vibration_rms"] += 2.0
    drift_report = evaluate_drift(shifted, profile, cfg)
    assert drift_report["overall_status"] == "SEVERE_DRIFT"
    assert drift_report["retrain_recommended"] is True
    temp_item = next(s for s in drift_report["sensors"] if s["sensor"] == "temperature")
    assert temp_item["psi"] >= 0.25
    assert temp_item["median_shift"] > 10.0


def test_drift_api_endpoint_detects_live_shift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "test_drift.db"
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

    settings = core_config.AppSettings(DATABASE_URL=f"sqlite:///{db_path}", MODELS_DIR=models_dir)
    monkeypatch.setattr(core_config, "_settings_cache", settings)
    app.dependency_overrides[get_db] = override_get_db
    clear_model_cache()

    try:
        with TestClient(app) as client:
            df = generate_pump_dataset(days=8, seed=42, include_sensor_faults=False)
            csv_bytes = df.iloc[:1500].drop(columns=["true_label"]).to_csv(index=False).encode("utf-8")

            r_train = client.post(
                "/api/v1/train",
                data={"asset_code": "PUMP-01", "mode": "isolation_forest"},
                files={"file": ("pump_train.csv", csv_bytes, "text/csv")},
            )
            assert r_train.status_code == 200

            # Initially stable over a full 72h load cycle of training data
            r_stable = client.get("/api/v1/assets/PUMP-01/drift", params={"window_hours": 72})
            assert r_stable.status_code == 200
            assert r_stable.json()["overall_status"] == "STABLE"

            # Stream 25 shifted future readings (temperature +15 C, vibration +1.5 mm/s)
            base_ts = datetime(2026, 12, 20, 0, 0, tzinfo=timezone.utc)
            records = [
                {
                    "asset_code": "PUMP-01",
                    "timestamp": (base_ts + timedelta(minutes=5 * i)).isoformat(),
                    "readings": {"temperature": 69.0 + (i % 3) * 0.2, "vibration_rms": 3.6, "pressure": 4.7},
                }
                for i in range(25)
            ]
            r_batch = client.post("/api/v1/predict/batch", json={"asset_code": "PUMP-01", "records": records})
            assert r_batch.status_code == 200

            # Check drift over last 6 hours (covers the 25 shifted readings)
            r_drift = client.get("/api/v1/assets/PUMP-01/drift", params={"window_hours": 6})
            assert r_drift.status_code == 200
            body = r_drift.json()
            assert body["overall_status"] == "SEVERE_DRIFT"
            assert body["retrain_recommended"] is True
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()
