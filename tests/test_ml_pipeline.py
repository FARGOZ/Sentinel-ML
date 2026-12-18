"""Unit tests for YAML configuration, Layer 1 preprocessing, time-based features, and dual ML engine."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from scripts.seed_sensors import (
    generate_cold_room_dataset,
    generate_pump_dataset,
    generate_server_dataset,
)
from src.core.config import AssetConfig, load_asset_config
from src.ml.features import build_features
from src.ml.predict import clear_model_cache, predict_single
from src.ml.preprocess import (
    check_hard_thresholds_single,
    check_sensor_health_single,
    detect_flatline_mask,
    prepare_ml_dataframe,
)
from src.ml.train import train_model


@pytest.fixture(scope="module")
def pump_config() -> AssetConfig:
    return load_asset_config("configs/assets/pump_industrial.yaml")


@pytest.fixture(scope="module")
def pump_df() -> pd.DataFrame:
    return generate_pump_dataset(days=14, seed=42, include_sensor_faults=True)


def test_yaml_validation_rejects_unknown_running_sensor(pump_config: AssetConfig) -> None:
    raw = pump_config.model_dump()
    raw["operating_state"]["running_condition"]["sensor"] = "nonexistent_sensor"
    with pytest.raises(ValueError, match="not defined in sensors"):
        AssetConfig.model_validate(raw)


def test_schema_hash_is_deterministic(pump_config: AssetConfig) -> None:
    assert pump_config.compute_schema_hash() == pump_config.compute_schema_hash()
    assert len(pump_config.compute_schema_hash()) == 64


def test_preprocess_excludes_idle_startup_and_sensor_faults(
    pump_df: pd.DataFrame, pump_config: AssetConfig
) -> None:
    clean_df, stats = prepare_ml_dataframe(pump_df, pump_config)
    assert stats["idle_rows_excluded"] > 0
    assert stats["startup_grace_rows_excluded"] > 0
    assert stats["sensor_fault_rows_excluded"] > 0
    assert stats["valid_running_rows"] == len(clean_df)
    assert (clean_df["pressure"] > 0.5).all()


def test_flatline_detection_flags_frozen_sensor() -> None:
    s = pd.Series([50.0, 50.1, 55.0, 55.0, 55.0, 55.0, 55.0])
    running = pd.Series([True] * len(s))
    mask = detect_flatline_mask(s, max_repeats=4, is_running=running)
    assert mask.tolist() == [False, False, False, False, False, True, True]


def test_sensor_health_and_hard_thresholds(pump_config: AssetConfig) -> None:
    oor = check_sensor_health_single(
        {"temperature": -50.0, "vibration_rms": 2.0, "pressure": 4.8},
        pd.DataFrame(),
        pump_config,
        is_running=True,
    )
    assert oor is not None
    assert oor.alert_type == "SENSOR_HEALTH"
    assert oor.severity == "HIGH"

    th = check_hard_thresholds_single(
        {"temperature": 96.0, "vibration_rms": 2.0, "pressure": 4.8},
        pump_config,
    )
    assert th is not None
    assert th.alert_type == "THRESHOLD"
    assert th.severity == "HIGH"


def test_features_segment_communication_gaps(pump_config: AssetConfig) -> None:
    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    # 8 contiguous points, then a 2-hour gap (> max_gap_minutes=30), then 3 points (< min_samples=6)
    times = [t0 + timedelta(minutes=5 * i) for i in range(8)] + [
        t0 + timedelta(minutes=200 + 5 * i) for i in range(3)
    ]
    df = pd.DataFrame(
        {
            "timestamp": times,
            "temperature": [54.0 + i * 0.2 for i in range(11)],
            "vibration_rms": [2.1] * 11,
            "pressure": [4.8] * 11,
        }
    )
    feat_df, feat_names = build_features(df, pump_config, drop_unready=False)
    assert len(feat_names) > 0
    # After the 2-hour gap, the 3 points must NOT be marked window_ready
    assert feat_df["__window_ready"].iloc[-1] is False or bool(feat_df["__window_ready"].iloc[-1]) is False
    # The 8th point (index 7) before the gap must be window_ready
    assert bool(feat_df["__window_ready"].iloc[7]) is True


def test_isolation_forest_and_random_forest_training_and_shap(
    pump_df: pd.DataFrame, pump_config: AssetConfig, tmp_path: Path
) -> None:
    clear_model_cache()
    train_unlabeled = pump_df.iloc[:2600].drop(columns=["true_label"])
    res_if = train_model(train_unlabeled, pump_config, models_dir=tmp_path, mode_override="isolation_forest")
    assert res_if.artifact_path.exists()
    assert res_if.metadata_path.exists()

    # Early multivariate drift point (below hard thresholds) must trigger ML_ANOMALY with SHAP
    drift_idx = 3060
    hist = pump_df.iloc[drift_idx - 25 : drift_idx].copy()
    row = pump_df.iloc[drift_idx]
    pred = predict_single(
        row["timestamp"],
        row[pump_config.sensor_names].to_dict(),
        hist,
        pump_config,
        res_if.artifact_path,
    )
    assert pred.status == "ALERT"
    assert pred.alert_type == "ML_ANOMALY"
    assert 0.50 <= pred.anomaly_score <= 1.0
    assert len(pred.root_causes) == 3
    assert abs(sum(rc["contribution_pct"] for rc in pred.root_causes) - 100.0) < 0.1

    # Supervised Random Forest with strict temporal split
    res_rf = train_model(pump_df, pump_config, models_dir=tmp_path, mode_override="random_forest")
    val_metrics = res_rf.metrics["validation_temporal_split"]
    assert val_metrics["precision"] >= 0.8
    assert val_metrics["f1_score"] >= 0.6


def test_coldroom_and_server_generators_train_cleanly(tmp_path: Path) -> None:
    cold_cfg = load_asset_config("configs/assets/cold_room.yaml")
    cold_df = generate_cold_room_dataset(days=7, seed=101, include_sensor_faults=True)
    res_cold = train_model(cold_df, cold_cfg, models_dir=tmp_path, mode_override="isolation_forest")
    assert res_cold.training_samples > 100
    assert res_cold.artifact_path.exists()

    srv_cfg = load_asset_config("configs/assets/homelab_server.yaml")
    srv_df = generate_server_dataset(days=2, seed=202, include_sensor_faults=True)
    res_srv = train_model(srv_df, srv_cfg, models_dir=tmp_path, mode_override="isolation_forest")
    assert res_srv.training_samples > 100
    assert res_srv.artifact_path.exists()
