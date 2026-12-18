"""Dedicated security hardening tests verifying all v1.5.1 audit remediations."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from scripts.seed_sensors import generate_pump_dataset
from src.api.main import app
from src.core import config as core_config
from src.core.config import NotificationConfig, load_asset_config
from src.core.database import Base, build_engine, get_db
from src.core.notifications import dispatch_alert_webhook, resolve_webhook_url, validate_webhook_url
from src.ml.predict import clear_model_cache, load_model_bundle
from src.ml.train import train_model


def test_ssrf_blocks_private_loopback_metadata_and_non_https() -> None:
    blocked_urls = [
        "http://93.184.216.34/hook",          # non-HTTPS
        "https://127.0.0.1/hook",             # loopback
        "https://localhost/hook",             # localhost
        "https://169.254.169.254/latest/meta-data/",  # cloud metadata
        "https://10.0.0.5/internal-plc",      # RFC1918 private
        "https://192.168.1.10/hook",          # RFC1918 private
    ]
    for url in blocked_urls:
        with pytest.raises(ValueError):
            validate_webhook_url(url, allow_private_ips=False)

    # Public HTTPS IP literal passes
    validate_webhook_url("https://93.184.216.34/webhook", allow_private_ips=False)


def test_webhook_env_allowlist_blocks_secret_exfiltration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://secret")
    monkeypatch.setenv("API_KEY", "super-secret-master")

    for forbidden in ("${DATABASE_URL}", "${API_KEY}"):
        cfg = NotificationConfig(enabled=True, webhook_url=forbidden)
        with pytest.raises(ValueError, match="not allowed"):
            resolve_webhook_url(cfg)

        res = dispatch_alert_webhook(cfg, "PUMP-01", "ML_ANOMALY", "HIGH", 0.9, "Test", [], "2026-12-17T00:00:00Z")
        assert res["sent"] is False
        assert res["reason"] == "blocked_env_var"


def test_joblib_path_confinement_and_sha256_tamper_detection(tmp_path: Path) -> None:
    clear_model_cache()
    cfg = load_asset_config("configs/assets/pump_industrial.yaml")
    df = generate_pump_dataset(days=7, seed=42, include_sensor_faults=False)
    models_dir = tmp_path / "models"
    other_dir = tmp_path / "other"
    other_dir.mkdir(parents=True, exist_ok=True)

    result = train_model(df, cfg, models_dir=models_dir, mode_override="isolation_forest")
    expected_sha = result.calibration["artifact_sha256"]
    assert len(expected_sha) == 64

    # 1. Valid path inside allowed_dir with matching SHA-256 loads cleanly
    loaded = load_model_bundle(result.artifact_path, allowed_dir=models_dir, expected_sha256=expected_sha)
    assert loaded.version == result.version

    # 2. Path outside allowed_dir is rejected BEFORE joblib.load
    with pytest.raises(ValueError, match="outside allowed directory"):
        load_model_bundle(result.artifact_path, allowed_dir=other_dir, expected_sha256=expected_sha)

    # 3. Tampered .joblib file is rejected BEFORE joblib.load
    with result.artifact_path.open("ab") as fh:
        fh.write(b"TAMPERED_BYTES")
    with pytest.raises(ValueError, match="integrity check failed"):
        load_model_bundle(result.artifact_path, allowed_dir=models_dir, expected_sha256=expected_sha)


def test_rbac_admin_vs_ingest_key_security_headers_and_upload_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "test_hardening.db"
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
        API_KEY="admin-master-key",
        INGEST_API_KEY="iot-ingest-only-key",
        MAX_UPLOAD_MB=1,
    )
    monkeypatch.setattr(core_config, "_settings_cache", settings)
    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as client:
            # Security headers present on responses
            r_health = client.get("/api/v1/health")
            assert r_health.status_code == 200
            assert r_health.headers["x-content-type-options"] == "nosniff"
            assert r_health.headers["x-frame-options"] == "DENY"
            assert r_health.headers["referrer-policy"] == "no-referrer"

            # /metrics requires admin key when API_KEY is set
            assert client.get("/metrics").status_code == 401
            assert client.get("/metrics", headers={"X-API-Key": "iot-ingest-only-key"}).status_code == 401
            assert client.get("/metrics", headers={"X-API-Key": "admin-master-key"}).status_code == 200

            # Ingest-only key works on /predict but is DENIED on admin /assets
            assert client.get("/api/v1/assets", headers={"X-API-Key": "iot-ingest-only-key"}).status_code == 401
            r_pred = client.post(
                "/api/v1/predict",
                headers={"X-API-Key": "iot-ingest-only-key"},
                json={
                    "asset_code": "PUMP-01",
                    "timestamp": datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc).isoformat(),
                    "readings": {"temperature": 24.0, "vibration_rms": 0.04, "pressure": 0.01},
                },
            )
            assert r_pred.status_code == 200

            # CSP header enforced on HTML shift reports
            r_rep = client.get("/api/v1/assets/PUMP-01/report", headers={"X-API-Key": "admin-master-key"})
            assert r_rep.status_code == 200
            assert "default-src 'none'" in r_rep.headers["content-security-policy"]

            # Oversized CSV (> 1 MB) rejected with 413
            oversized = b"timestamp,temperature,vibration_rms,pressure\n" + (b"2026-01-01T00:00:00Z,50,2,4\n" * 50000)
            r_big = client.post(
                "/api/v1/train",
                headers={"X-API-Key": "admin-master-key"},
                data={"asset_code": "PUMP-01"},
                files={"file": ("huge.csv", oversized, "text/csv")},
            )
            assert r_big.status_code == 413
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()
