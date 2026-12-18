"""Tests for No-Code Asset YAML Builder (POST /assets) and Bilingual HTML Shift Reports."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from src.api.main import app
from src.core import config as core_config
from src.core.database import Base, build_engine, get_db
from src.core.reporting import render_executive_report_html


def test_html_report_escapes_untrusted_strings_and_supports_en_es() -> None:
    health = {
        "health_score": 82.5,
        "status": "HEALTHY",
        "penalties": {"sensor_health": 0.0, "ml_anomalies": 17.5},
        "time_to_threshold": [
            {
                "sensor": "temperature",
                "unit": "C",
                "current_value": 58.2,
                "slope_per_hour": 0.1,
                "r_squared": 0.12,
                "hours_to_critical": None,
                "status": "STABLE",
            }
        ],
    }
    html_en = render_executive_report_html(
        asset_code="PUMP-01",
        equipment_type="<script>alert(1)</script>",
        active_model_version="IF-v1",
        window_hours=24,
        health_data=health,
        drift_data=None,
        alerts=[],
        lang="en",
    )
    assert "Executive Shift Report" in html_en
    assert "<script>alert(1)</script>" not in html_en
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_en

    html_es = render_executive_report_html(
        asset_code="PUMP-01",
        equipment_type="Bomba",
        active_model_version=None,
        window_hours=24,
        health_data=health,
        drift_data=None,
        alerts=[],
        lang="es",
    )
    assert "Reporte Ejecutivo de Turno" in html_es


def test_create_asset_yaml_and_download_shift_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "test_builder.db"
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    test_engine = build_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    settings = core_config.AppSettings(DATABASE_URL=f"sqlite:///{db_path}", ASSET_CONFIG_DIR=cfg_dir)
    monkeypatch.setattr(core_config, "_settings_cache", settings)
    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as client:
            payload = {
                "asset": {
                    "code": "MOTOR-99",
                    "equipment_type": "Induction Motor",
                    "description": "Created via No-Code API test",
                },
                "sampling": {
                    "expected_interval_seconds": 60,
                    "max_gap_minutes": 15,
                    "startup_grace_minutes": 5,
                },
                "sensors": [
                    {
                        "name": "temperature",
                        "unit": "C",
                        "physical_range": [0.0, 140.0],
                        "flatline_max_repeats": 10,
                        "hard_thresholds": {"warn_high": 85.0, "crit_high": 100.0},
                    },
                    {
                        "name": "current",
                        "unit": "A",
                        "physical_range": [0.0, 80.0],
                        "flatline_max_repeats": 10,
                        "hard_thresholds": {"warn_high": 45.0, "crit_high": 55.0},
                    },
                ],
            }
            r_create = client.post("/api/v1/assets", json=payload)
            assert r_create.status_code == 201
            assert r_create.json()["code"] == "MOTOR-99"
            assert (cfg_dir / "motor-99.yaml").exists()

            # Verify newly created asset appears in GET /api/v1/assets
            r_list = client.get("/api/v1/assets")
            assert r_list.status_code == 200
            assert any(a["code"] == "MOTOR-99" for a in r_list.json())

            # Download bilingual HTML shift report for the new asset
            r_rep_es = client.get("/api/v1/assets/MOTOR-99/report", params={"window_hours": 12, "lang": "es"})
            assert r_rep_es.status_code == 200
            assert "text/html" in r_rep_es.headers["content-type"]
            assert "MOTOR-99" in r_rep_es.text
            assert "Reporte Ejecutivo de Turno" in r_rep_es.text
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()
