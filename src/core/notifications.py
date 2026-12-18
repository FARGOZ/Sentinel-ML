"""Fault-tolerant, SSRF-hardened webhook notification dispatcher with anti-flood cooldown.

Supports generic JSON webhooks, Discord, Slack/Teams, and Telegram Bot API using httpx.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import socket
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from src.core.config import NotificationConfig, get_settings

logger = logging.getLogger(__name__)

SEVERITY_RANK: dict[str, int] = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
ALLOWED_ENV_PREFIXES: tuple[str, ...] = ("ALERT_", "WEBHOOK_", "SENTINEL_WEBHOOK_")

# In-memory cooldown tracker: (asset_code, alert_type) -> last_sent_monotonic_time
_LAST_SENT: dict[tuple[str, str], float] = {}


def reset_cooldowns() -> None:
    """Clear in-memory notification cooldowns (useful in tests)."""
    _LAST_SENT.clear()


def resolve_webhook_url(config: NotificationConfig) -> str | None:
    """Resolve webhook URL from YAML (strictly allowlisted ${ALERT_*} env vars) or ALERT_WEBHOOK_URL."""
    raw = config.webhook_url or os.getenv("ALERT_WEBHOOK_URL")
    if not raw:
        return None
    raw = raw.strip()
    if raw.startswith("${") and raw.endswith("}"):
        env_name = raw[2:-1].strip()
        if not env_name.startswith(ALLOWED_ENV_PREFIXES):
            raise ValueError(
                f"Environment variable '{env_name}' is not allowed in webhook_url. "
                f"Allowed prefixes: {ALLOWED_ENV_PREFIXES}"
            )
        return os.getenv(env_name)
    return raw


def _is_blocked_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_webhook_url(url: str, allow_private_ips: bool | None = None) -> None:
    """Validate webhook URL scheme and block SSRF targets (loopback, private, cloud metadata IPs)."""
    parsed = urlparse(url)
    settings = get_settings()
    allow_private = settings.allow_private_webhooks if allow_private_ips is None else allow_private_ips

    allowed_schemes = ("https", "http") if allow_private else ("https",)
    if parsed.scheme.lower() not in allowed_schemes:
        raise ValueError(f"Webhook URL scheme '{parsed.scheme}' is not permitted (expected {allowed_schemes}).")

    hostname = parsed.hostname
    if not hostname:
        raise ValueError("Webhook URL must contain a valid hostname.")

    if allow_private:
        return

    lowered = hostname.lower()
    if lowered in ("localhost", "localhost.localdomain") or lowered.endswith(".local"):
        raise ValueError(f"Webhook target hostname '{hostname}' is blocked (SSRF protection).")

    # Check direct IP literal first
    try:
        if _is_blocked_ip(hostname):
            raise ValueError(f"Webhook target IP '{hostname}' is blocked (SSRF protection).")
        return
    except ValueError as exc:
        if "SSRF protection" in str(exc):
            raise

    # Resolve DNS and verify every resolved address is publicly routable
    try:
        addr_info = socket.getaddrinfo(hostname, parsed.port or 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ValueError(f"Webhook hostname '{hostname}' could not be resolved.") from exc

    for entry in addr_info:
        resolved_ip = entry[4][0]
        if _is_blocked_ip(resolved_ip):
            raise ValueError(f"Webhook hostname '{hostname}' resolved to blocked IP '{resolved_ip}' (SSRF protection).")


def format_webhook_payload(
    provider: str,
    asset_code: str,
    alert_type: str,
    severity: str,
    anomaly_score: float,
    message: str,
    root_causes: list[dict[str, Any]],
    timestamp_iso: str,
    telegram_chat_id: str | None = None,
) -> dict[str, Any]:
    """Build provider-specific JSON payload for generic, Discord, Slack, or Telegram webhooks."""
    drivers = ", ".join(
        f"{rc['sensor']} ({rc['contribution_pct']:.1f}%)"
        for rc in root_causes[:3]
    ) or "N/A"
    summary_text = (
        f"[Sentinel-ML | {severity}] Asset: {asset_code} | Type: {alert_type} | "
        f"Score: {anomaly_score:.2f}\n"
        f"Time: {timestamp_iso}\n"
        f"Drivers: {drivers}\n"
        f"Detail: {message}"
    )

    if provider == "discord":
        color_map = {"LOW": 0xF59E0B, "MEDIUM": 0xF97316, "HIGH": 0xEF4444}
        return {
            "username": "Sentinel-ML",
            "embeds": [
                {
                    "title": f"[{severity}] {asset_code} — {alert_type}",
                    "description": message,
                    "color": color_map.get(severity, 0xEF4444),
                    "fields": [
                        {"name": "Anomaly Score", "value": f"{anomaly_score:.2f}", "inline": True},
                        {"name": "Top Drivers", "value": drivers, "inline": True},
                        {"name": "Timestamp", "value": timestamp_iso, "inline": False},
                    ],
                }
            ],
        }

    if provider == "slack":
        return {"text": summary_text}

    if provider == "telegram":
        return {
            "chat_id": telegram_chat_id or os.getenv("TELEGRAM_CHAT_ID", ""),
            "text": summary_text,
        }

    return {
        "source": "sentinel-ml",
        "asset_code": asset_code,
        "alert_type": alert_type,
        "severity": severity,
        "anomaly_score": anomaly_score,
        "timestamp": timestamp_iso,
        "message": message,
        "root_causes": root_causes,
    }


def dispatch_alert_webhook(
    notif_cfg: NotificationConfig,
    asset_code: str,
    alert_type: str,
    severity: str,
    anomaly_score: float,
    message: str,
    root_causes: list[dict[str, Any]],
    timestamp_iso: str,
    bypass_cooldown: bool = False,
) -> dict[str, Any]:
    """Send an alert notification if enabled, SSRF-safe, above min_severity, and outside cooldown."""
    if not notif_cfg.enabled:
        return {"sent": False, "reason": "disabled"}

    try:
        url = resolve_webhook_url(notif_cfg)
    except ValueError as exc:
        logger.warning("Blocked unsafe webhook env reference for %s: %s", asset_code, exc)
        return {"sent": False, "reason": "blocked_env_var"}

    if not url:
        return {"sent": False, "reason": "missing_webhook_url"}

    try:
        validate_webhook_url(url)
    except ValueError as exc:
        logger.warning("Blocked unsafe webhook URL for %s: %s", asset_code, exc)
        return {"sent": False, "reason": "blocked_url"}

    if SEVERITY_RANK.get(severity, 0) < SEVERITY_RANK.get(notif_cfg.min_severity, 2):
        return {"sent": False, "reason": "below_min_severity"}

    key = (asset_code, alert_type)
    now = time.monotonic()
    last = _LAST_SENT.get(key)
    if not bypass_cooldown and last is not None and (now - last) < notif_cfg.cooldown_seconds:
        return {"sent": False, "reason": "cooldown_active"}

    payload = format_webhook_payload(
        provider=notif_cfg.provider,
        asset_code=asset_code,
        alert_type=alert_type,
        severity=severity,
        anomaly_score=anomaly_score,
        message=message,
        root_causes=root_causes,
        timestamp_iso=timestamp_iso,
        telegram_chat_id=notif_cfg.telegram_chat_id,
    )

    try:
        with httpx.Client(timeout=notif_cfg.timeout_seconds, follow_redirects=False) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
        _LAST_SENT[key] = now
        return {"sent": True, "status_code": resp.status_code, "provider": notif_cfg.provider}
    except Exception as exc:
        logger.warning("Webhook delivery failed for %s (%s): %s", asset_code, notif_cfg.provider, exc)
        return {"sent": False, "reason": "delivery_error"}
