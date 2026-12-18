"""Unit tests for webhook notification formatting, severity gating, cooldown, and fault tolerance."""

from __future__ import annotations

import httpx
import pytest

from src.core.config import NotificationConfig
from src.core.notifications import (
    dispatch_alert_webhook,
    format_webhook_payload,
    reset_cooldowns,
    resolve_webhook_url,
)


def test_format_webhook_payloads_for_all_providers() -> None:
    causes = [{"sensor": "vibration_rms", "contribution_pct": 62.5}]

    generic = format_webhook_payload("generic", "PUMP-01", "ML_ANOMALY", "HIGH", 0.88, "Drift", causes, "2026-12-17T10:00:00Z")
    assert generic["source"] == "sentinel-ml"
    assert generic["asset_code"] == "PUMP-01"

    discord = format_webhook_payload("discord", "PUMP-01", "ML_ANOMALY", "HIGH", 0.88, "Drift", causes, "2026-12-17T10:00:00Z")
    assert "embeds" in discord and len(discord["embeds"]) == 1

    slack = format_webhook_payload("slack", "PUMP-01", "ML_ANOMALY", "MEDIUM", 0.74, "Drift", causes, "2026-12-17T10:00:00Z")
    assert "PUMP-01" in slack["text"]

    telegram = format_webhook_payload(
        "telegram", "PUMP-01", "SENSOR_HEALTH", "HIGH", 1.0, "OOR", causes, "2026-12-17T10:00:00Z", telegram_chat_id="12345"
    )
    assert telegram["chat_id"] == "12345"
    assert "SENSOR_HEALTH" in telegram["text"]


def test_env_var_webhook_url_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_TEST_HOOK", "https://hooks.example.test/abc")
    cfg = NotificationConfig(enabled=True, webhook_url="${MY_TEST_HOOK}")
    assert resolve_webhook_url(cfg) == "https://hooks.example.test/abc"


def test_severity_gating_and_antiflood_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_cooldowns()
    calls: list[dict] = []

    class DummyResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

    class DummyClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def post(self, url: str, json: dict):
            calls.append({"url": url, "json": json})
            return DummyResponse()

    monkeypatch.setattr(httpx, "Client", DummyClient)

    cfg = NotificationConfig(
        enabled=True,
        provider="generic",
        webhook_url="https://hooks.example.test/sentinel",
        min_severity="MEDIUM",
        cooldown_seconds=300,
    )

    # LOW severity must be skipped when min_severity=MEDIUM
    r_low = dispatch_alert_webhook(cfg, "PUMP-01", "ML_ANOMALY", "LOW", 0.55, "Low", [], "2026-12-17T10:00:00Z")
    assert r_low["sent"] is False
    assert r_low["reason"] == "below_min_severity"

    # First MEDIUM alert must send
    r1 = dispatch_alert_webhook(cfg, "PUMP-01", "ML_ANOMALY", "MEDIUM", 0.76, "Drift", [], "2026-12-17T10:05:00Z")
    assert r1["sent"] is True
    assert len(calls) == 1

    # Immediate repeat for same (asset, alert_type) must be suppressed by cooldown
    r2 = dispatch_alert_webhook(cfg, "PUMP-01", "ML_ANOMALY", "HIGH", 0.92, "Drift", [], "2026-12-17T10:06:00Z")
    assert r2["sent"] is False
    assert r2["reason"] == "cooldown_active"
    assert len(calls) == 1

    # Different alert_type (SENSOR_HEALTH) is NOT blocked by ML_ANOMALY cooldown
    r3 = dispatch_alert_webhook(cfg, "PUMP-01", "SENSOR_HEALTH", "HIGH", 1.0, "Broken", [], "2026-12-17T10:06:00Z")
    assert r3["sent"] is True
    assert len(calls) == 2


def test_webhook_failure_is_fault_tolerant(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_cooldowns()

    class FailingClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def post(self, url: str, json: dict):
            raise httpx.ConnectError("network unreachable")

    monkeypatch.setattr(httpx, "Client", FailingClient)
    cfg = NotificationConfig(enabled=True, webhook_url="https://unreachable.invalid/hook")
    res = dispatch_alert_webhook(cfg, "PUMP-01", "THRESHOLD", "HIGH", 0.95, "Overtemp", [], "2026-12-17T10:00:00Z")
    assert res["sent"] is False
    assert "delivery_error" in res["reason"]
