"""Shared CORS utilities for the brains server.

Provides a consistent CORS allowlist and helper for generating CORS headers across all server endpoints (WebRTC,
session API, log viewer, etc.).
"""

from typing import Final

import aiohttp.web

#: Origins allowed for CORS requests.
ALLOWED_ORIGINS: Final = frozenset({"https://dashboard.lightberry.com", "http://localhost:3000"})


def cors_headers(request: aiohttp.web.Request) -> dict[str, str]:
    """Return CORS headers if the request Origin is in the allowlist.

    Allows:
    - Exact matches against `ALLOWED_ORIGINS`
    - Any `*.vercel.app` origin (for Vercel preview deployments)
    """
    origin = request.headers.get("Origin", "")
    return (
        {"Access-Control-Allow-Origin": origin, "Vary": "Origin"}
        if origin in ALLOWED_ORIGINS or "vercel.app" in origin
        else {"Vary": "Origin"}
    )
