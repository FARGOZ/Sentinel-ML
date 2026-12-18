"""Tests for optional X-API-Key authentication and MQTT bridge message parsing."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from scripts.mqtt_bridge import parse_mqtt_message
from src.api.main import app
from src.core import config as core_config
from src.core.database import Base, build_engine, get_db


def test_api_key_enforced_only_when_configured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "test_sec.db"
    test_engine = build_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    settings = core_config.AppSettings(DATABASE_URL=f"sqlite:///{db_path}", API_KEY="secret-sentinel-key")
    monkeypatch.setattr(core_config, "_settings_cache", settings)
    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as client:
            # /health remains public for Docker/load-balancer checks
            assert client.get("/api/v1/health").status_code == 200

            # Protected endpoints reject missing or wrong X-API-Key
            assert client.get("/api/v1/assets").status_code == 401
            assert client.get("/api/v1/assets", headers={"X-API-Key": "wrong"}).status_code == 401

            # Correct X-API-Key succeeds
            ok = client.get("/api/v1/assets", headers={"X-API-Key": "secret-sentinel-key"})
            assert ok.status_code == 200
            assert len(ok.json()) >= 3
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()


def test_mqtt_parse_flat_and_nested_payloads() -> None:
    flat = parse_mqtt_message(
        "sentinel/PUMP-01/telemetry",
        b'{"temperature": 55.1, "vibration_rms": 2.2, "pressure": 4.8}',
    )
    assert flat["asset_code"] == "PUMP-01"
    assert flat["readings"]["temperature"] == 55.1
    assert flat["persist"] is True
    assert "T" in flat["timestamp"]

    nested = parse_mqtt_message(
        "factory/line1",
        b'{"asset_code": "COLDROOM-01", "timestamp": "2026-12-17T10:00:00Z", "readings": {"temperature": 2.1}}',
    )
    assert nested["asset_code"] == "COLDROOM-01"
    assert nested["timestamp"] == "2026-12-17T10:00:00Z"
    assert nested["readings"] == {"temperature": 2.1}


def test_mqtt_parse_rejects_invalid_payloads() -> None:
    with pytest.raises(ValueError, match="Invalid UTF-8 JSON"):
        parse_mqtt_message("sentinel/PUMP-01/telemetry", b"not-json")

    with pytest.raises(ValueError, match="No sensor readings"):
        parse_mqtt_message("sentinel/PUMP-01/telemetry", b'{"asset_code": "PUMP-01"}')
