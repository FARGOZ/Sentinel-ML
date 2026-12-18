"""Optional X-API-Key header authentication for production / exposed edge deployments.

When API_KEY is unset (default), authentication is disabled for local Plug & Play usage.
"""

from __future__ import annotations

import hmac

from fastapi import Header, HTTPException, status

from src.core.config import get_settings


def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """FastAPI dependency enforcing X-API-Key only when API_KEY is configured in environment."""
    expected = get_settings().api_key
    if not expected:
        return

    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )
