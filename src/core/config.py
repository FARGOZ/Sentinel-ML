"""Application settings and declarative YAML asset configuration loader."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Global runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(default="sqlite:///./sentinel.db", alias="DATABASE_URL")
    asset_config_dir: Path = Field(default=Path("configs/assets"), alias="ASSET_CONFIG_DIR")
    models_dir: Path = Field(default=Path("models"), alias="MODELS_DIR")
    data_dir: Path = Field(default=Path("data"), alias="DATA_DIR")
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_format: str = Field(default="text", alias="LOG_FORMAT")
    api_base_url: str = Field(default="http://localhost:8000", alias="API_BASE_URL")
    api_key: str | None = Field(default=None, alias="API_KEY")
    ingest_api_key: str | None = Field(default=None, alias="INGEST_API_KEY")
    max_upload_mb: int = Field(default=25, ge=1, le=500, alias="MAX_UPLOAD_MB")
    max_retrain_rows: int = Field(default=50000, ge=100, le=1000000, alias="MAX_RETRAIN_ROWS")
    allow_private_webhooks: bool = Field(default=False, alias="ALLOW_PRIVATE_WEBHOOKS")
    cors_origins: str = Field(default="", alias="CORS_ORIGINS")


class AssetIdentity(BaseModel):
    """Basic metadata identifying a monitored physical or logical asset."""

    code: str = Field(..., min_length=1, max_length=60)
    equipment_type: str = Field(..., min_length=1, max_length=100)
    description: str = Field(default="")


class SamplingConfig(BaseModel):
    """Expected telemetry cadence, gap tolerance, and startup grace period."""

    expected_interval_seconds: int = Field(default=300, gt=0)
    max_gap_minutes: int = Field(default=30, gt=0)
    startup_grace_minutes: int = Field(default=15, ge=0)


class RunningCondition(BaseModel):
    """Structured condition determining whether the asset is actively running."""

    sensor: str = Field(..., min_length=1)
    operator: Literal[">", ">=", "<", "<=", "==", "!="] = ">"
    value: float

    def evaluate(self, reading_value: float) -> bool:
        """Evaluate the running condition against a single sensor value."""
        ops = {
            ">": reading_value > self.value,
            ">=": reading_value >= self.value,
            "<": reading_value < self.value,
            "<=": reading_value <= self.value,
            "==": reading_value == self.value,
            "!=": reading_value != self.value,
        }
        return ops[self.operator]


class OperatingStateConfig(BaseModel):
    """Operating regime configuration for distinguishing idle vs. running states."""

    running_condition: RunningCondition | None = None


class HardThresholds(BaseModel):
    """Layer 1 deterministic safety thresholds independent of ML."""

    warn_low: float | None = None
    warn_high: float | None = None
    crit_low: float | None = None
    crit_high: float | None = None

    @model_validator(mode="after")
    def validate_threshold_order(self) -> HardThresholds:
        if (
            self.crit_low is not None
            and self.warn_low is not None
            and self.crit_low > self.warn_low
        ):
            raise ValueError("crit_low must be <= warn_low")
        if (
            self.warn_high is not None
            and self.crit_high is not None
            and self.warn_high > self.crit_high
        ):
            raise ValueError("warn_high must be <= crit_high")
        return self


class SensorConfig(BaseModel):
    """Definition of a single sensor channel, physical bounds, and Layer 1 rules."""

    name: str = Field(..., min_length=1, max_length=80)
    unit: str = Field(..., min_length=1, max_length=30)
    physical_range: tuple[float, float]
    flatline_max_repeats: int = Field(default=12, ge=2)
    hard_thresholds: HardThresholds = Field(default_factory=HardThresholds)

    @field_validator("physical_range")
    @classmethod
    def validate_physical_range(cls, value: tuple[float, float]) -> tuple[float, float]:
        low, high = value
        if low >= high:
            raise ValueError(f"physical_range min ({low}) must be strictly less than max ({high})")
        return value


class FeatureConfig(BaseModel):
    """Time-based rolling window feature engineering parameters."""

    short_window_minutes: int = Field(default=60, gt=0)
    long_window_minutes: int | None = Field(default=360, gt=0)
    min_samples_in_window: int = Field(default=6, ge=2)

    @model_validator(mode="after")
    def validate_windows(self) -> FeatureConfig:
        if (
            self.long_window_minutes is not None
            and self.long_window_minutes <= self.short_window_minutes
        ):
            raise ValueError("long_window_minutes must be strictly greater than short_window_minutes")
        return self


class SeverityPercentiles(BaseModel):
    """Empirical percentiles used to calibrate anomaly scores into severities."""

    low: float = Field(default=95.0, gt=0.0, lt=100.0)
    medium: float = Field(default=98.0, gt=0.0, lt=100.0)
    high: float = Field(default=99.5, gt=0.0, lt=100.0)

    @model_validator(mode="after")
    def validate_order(self) -> SeverityPercentiles:
        if not (self.low < self.medium < self.high):
            raise ValueError("severity_percentiles must satisfy low < medium < high")
        return self


class ModelConfig(BaseModel):
    """Dual ML engine configuration (unsupervised Isolation Forest / supervised Random Forest)."""

    mode: Literal["isolation_forest", "random_forest"] = "isolation_forest"
    contamination: float = Field(default=0.02, gt=0.0, lt=0.5)
    n_estimators: int = Field(default=200, ge=10, le=2000)
    random_state: int = Field(default=42)
    severity_percentiles: SeverityPercentiles = Field(default_factory=SeverityPercentiles)


class NotificationConfig(BaseModel):
    """Optional webhook alerting configuration with anti-flood cooldown."""

    enabled: bool = False
    provider: Literal["generic", "discord", "slack", "telegram"] = "generic"
    webhook_url: str | None = None
    telegram_chat_id: str | None = None
    min_severity: Literal["LOW", "MEDIUM", "HIGH"] = "MEDIUM"
    cooldown_seconds: int = Field(default=300, ge=0)
    timeout_seconds: float = Field(default=5.0, gt=0.0, le=30.0)


class AssetConfig(BaseModel):
    """Complete declarative YAML configuration for a single monitored asset."""

    asset: AssetIdentity
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    operating_state: OperatingStateConfig = Field(default_factory=OperatingStateConfig)
    sensors: list[SensorConfig] = Field(..., min_length=1)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    notifications: NotificationConfig = Field(default_factory=NotificationConfig)

    @model_validator(mode="after")
    def validate_sensors_and_references(self) -> AssetConfig:
        names = [s.name for s in self.sensors]
        if len(names) != len(set(names)):
            raise ValueError("Sensor names within an asset configuration must be unique")

        rc = self.operating_state.running_condition
        if rc is not None and rc.sensor not in names:
            raise ValueError(
                f"operating_state.running_condition.sensor '{rc.sensor}' "
                f"is not defined in sensors: {names}"
            )
        return self

    @property
    def sensor_names(self) -> list[str]:
        return [s.name for s in self.sensors]

    def get_sensor(self, name: str) -> SensorConfig | None:
        for sensor in self.sensors:
            if sensor.name == name:
                return sensor
        return None

    def compute_schema_hash(self) -> str:
        """Deterministic SHA-256 hash of feature-relevant config fields for MLOps compatibility."""
        payload = {
            "asset_code": self.asset.code,
            "sensors": sorted(self.sensor_names),
            "short_window_minutes": self.features.short_window_minutes,
            "long_window_minutes": self.features.long_window_minutes,
            "min_samples_in_window": self.features.min_samples_in_window,
            "running_condition": (
                self.operating_state.running_condition.model_dump()
                if self.operating_state.running_condition
                else None
            ),
        }
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def load_asset_config(yaml_path: str | Path) -> AssetConfig:
    """Load and validate a single asset YAML configuration file."""
    path = Path(yaml_path)
    if not path.exists():
        raise FileNotFoundError(f"Asset configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML structure in {path}: expected mapping at root")
    return AssetConfig.model_validate(raw)


def parse_asset_config_yaml(yaml_content: str) -> AssetConfig:
    """Parse and validate an asset configuration from a raw YAML string."""
    raw = yaml.safe_load(yaml_content)
    if not isinstance(raw, dict):
        raise ValueError("Invalid YAML content: expected mapping at root")
    return AssetConfig.model_validate(raw)


def load_all_asset_configs(config_dir: str | Path | None = None) -> dict[str, AssetConfig]:
    """Load all *.yaml / *.yml asset configurations from the configured directory."""
    directory = Path(config_dir) if config_dir is not None else get_settings().asset_config_dir
    configs: dict[str, AssetConfig] = {}
    if not directory.exists():
        return configs

    for path in sorted(list(directory.glob("*.yaml")) + list(directory.glob("*.yml"))):
        cfg = load_asset_config(path)
        configs[cfg.asset.code] = cfg
    return configs


def get_asset_config_by_code(
    asset_code: str,
    config_dir: str | Path | None = None,
) -> AssetConfig | None:
    """Return the validated AssetConfig matching an asset code, if present."""
    return load_all_asset_configs(config_dir).get(asset_code)


_settings_cache: AppSettings | None = None


def get_settings() -> AppSettings:
    """Return cached application settings."""
    global _settings_cache
    if _settings_cache is None:
        _settings_cache = AppSettings()
    return _settings_cache
