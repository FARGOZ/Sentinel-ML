"""Role-aware X-API-Key authentication (Admin vs. Ingest-only) for Sentinel-ML.

- When neither API_KEY nor INGEST_API_KEY is set, auth is disabled for local Plug & Play use
  (a prominent startup WARNING is logged).
- When API_KEY is set:
    * Admin endpoints require API_KEY.
    * Ingest endpoints (/predict, /predict/batch) accept either INGEST_API_KEY or API_KEY.
"""

from __future__ import annotations

import hmac

from fastapi import Header, HTTPException, status

from src.core.config import get_settings


def verify_admin_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Require the master API_KEY for administrative, training, config, and metrics endpoints."""
    expected = get_settings().api_key
    if not expected:
        return

    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing admin X-API-Key header.",
        )


def verify_ingest_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Allow either least-privilege INGEST_API_KEY or master API_KEY on /predict endpoints."""
    settings = get_settings()
    allowed = [k for k in (settings.ingest_api_key, settings.api_key) if k]
    if not allowed:
        return

    if not x_api_key or not any(hmac.compare_digest(x_api_key, candidate) for candidate in allowed):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing ingest X-API-Key header.",
        )


# Backward-compatible alias
verify_api_key = verify_admin_key
