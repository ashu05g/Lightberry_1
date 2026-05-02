"""Authentication for the log viewer and dashboard API.

Supports two authentication methods:

1. **Cookie auth** — shared password stored in GCP Secret Manager
   (secret name `log-viewer-password`) or the `LOG_VIEWER_PASSWORD`
   environment variable. Used by the browser-based log viewer UI.

2. **JWT auth** — Bearer tokens signed with `DASHBOARD_JWT_SECRET`.
   Used by the dashboard to access session/log endpoints over WSS and
   HTTP through a load balancer. Also supports a `token` query parameter
   for WebSocket connections.

If no password is configured, cookie authentication falls back to a
default password (with a warning log at startup).
"""

import asyncio
import hashlib
import hmac
import json
import logging
import secrets
import time
from collections.abc import Awaitable, Callable
from html import escape
from pathlib import Path
from urllib.parse import quote

import aiohttp.web
import jwt

from brains_server.platforms.gcp import GcpSecretAccessor

_LOGGER = logging.getLogger(__name__)

_UI_DIRECTORY = Path(__file__).parent.parent / "ui"

#: How long auth cookies are valid.
_COOKIE_MAX_AGE = 7 * 24 * 3600  # 7 days

_COOKIE_NAME = "lb_auth"

#: Path prefixes that require authentication.
_PROTECTED_PREFIXES = ("/sessions", "/logs.js", "/streaming.js", "/api/")

#: SHA-256 hex digest of the default password ("LetThereBeLightberry").
_DEFAULT_PASSWORD_HASH = "3fb4f841a6269918e95fe8a5659d060da334a3c91e8aa8f074cc27f9c658eb79"


# ---------------------------------------------------------------------------
# Signed cookie helpers
# ---------------------------------------------------------------------------


def _sign(payload: str, secret: bytes) -> str:
    return hmac.new(secret, payload.encode(), hashlib.sha256).hexdigest()


def _make_cookie(secret: bytes) -> str:
    payload = json.dumps({"ok": True, "exp": int(time.time()) + _COOKIE_MAX_AGE})
    return f"{payload}|{_sign(payload, secret)}"


def _verify_cookie(value: str, secret: bytes) -> bool:
    """Verify a signed cookie. Returns True if valid."""
    if "|" not in value:
        return False
    payload, sig = value.rsplit("|", 1)
    if not hmac.compare_digest(sig, _sign(payload, secret)):
        return False
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return False
    return not data.get("exp", 0) < time.time()


# ---------------------------------------------------------------------------
# JWT helpers
# ---------------------------------------------------------------------------


def _extract_jwt_token(request: aiohttp.web.Request) -> str | None:
    """Extract a JWT token from the request.

    Checks (in order):
    1. `Authorization: Bearer <token>` header
    2. `token` query parameter (for WebSocket connections)

    Returns the raw token string, or `None` if not found.
    """
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        return auth_header[7:]

    return request.query.get("token", None)


def _verify_jwt(token: str, jwt_secret: str) -> bool:
    """Verify a JWT token.

    Returns:
        True if valid.
    """
    try:
        jwt.decode(token, jwt_secret, algorithms=["HS256"])
    except jwt.ExpiredSignatureError:
        _LOGGER.debug("JWT token has expired")
    except jwt.InvalidTokenError as e:
        _LOGGER.debug("Invalid JWT token: %s", e)
    else:
        return True
    return False


#: Login page HTML template (loaded once at import time).
_LOGIN_PAGE = (_UI_DIRECTORY / "login.html").read_text()


# ---------------------------------------------------------------------------
# LogViewerAuth
# ---------------------------------------------------------------------------


class LogViewerAuth:
    """Authentication handler — middleware + routes.

    Supports JWT (for dashboard API access) and cookie-based password auth (for the browser UI).
    """

    def __init__(self, password: str, jwt_secret: str | None = None) -> None:
        # Store only a SHA-256 hash — never keep the plaintext in memory.
        self._password_hash = hashlib.sha256(password.encode()).hexdigest()
        self._cookie_secret = secrets.token_bytes(32)
        self._jwt_secret = jwt_secret

    @classmethod
    def from_hash(cls, password_hash: str, jwt_secret: str | None = None) -> LogViewerAuth:
        """Create an instance with a pre-computed SHA-256 hex digest."""
        instance = cls.__new__(cls)
        object.__setattr__(instance, "_password_hash", password_hash)
        object.__setattr__(instance, "_cookie_secret", secrets.token_bytes(32))
        object.__setattr__(instance, "_jwt_secret", jwt_secret)
        return instance

    # -- Middleware -----------------------------------------------------------

    @aiohttp.web.middleware
    async def middleware(
        self,
        request: aiohttp.web.Request,
        handler: Callable[[aiohttp.web.Request], Awaitable[aiohttp.web.StreamResponse]],
    ) -> aiohttp.web.StreamResponse:
        path = request.path

        if path.startswith("/auth/"):
            return await handler(request)

        if not any(path.startswith(p) for p in _PROTECTED_PREFIXES):
            return await handler(request)

        # --- JWT authentication (checked first) ---
        token = _extract_jwt_token(request)
        if token is not None:
            if self._jwt_secret and _verify_jwt(token, self._jwt_secret):
                return await handler(request)
            # JWT was present but invalid — return 401 JSON (no redirect).
            return aiohttp.web.json_response({"error": "Invalid or expired token"}, status=401)

        # --- Cookie authentication (fallback for browser UI) ---
        cookie = request.cookies.get(_COOKIE_NAME)
        if cookie and _verify_cookie(cookie, self._cookie_secret):
            return await handler(request)

        # For /api/ paths, return JSON 401 instead of redirect.
        if path.startswith("/api/"):
            return aiohttp.web.json_response({"error": "Authentication required"}, status=401)

        raise aiohttp.web.HTTPFound(f"/auth/login?redirect={quote(request.path_qs)}")

    # -- Route handlers ------------------------------------------------------

    async def handle_login(self, request: aiohttp.web.Request) -> aiohttp.web.Response:
        """Show the login form or verify the password."""
        if request.method == "POST":
            form = await request.post()
            password = str(form.get("password", ""))
            redirect_to = str(form.get("redirect", "/sessions"))
            if not redirect_to.startswith("/") or redirect_to.startswith("//"):
                redirect_to = "/sessions"

            if hmac.compare_digest(hashlib.sha256(password.encode()).hexdigest(), self._password_hash):
                _LOGGER.info("Log viewer login successful")
                response = aiohttp.web.HTTPFound(redirect_to)
                response.set_cookie(
                    _COOKIE_NAME,
                    _make_cookie(self._cookie_secret),
                    max_age=_COOKIE_MAX_AGE,
                    httponly=True,
                    samesite="Lax",
                )
                raise response

            _LOGGER.warning("Log viewer login failed (wrong password)")
            html = _LOGIN_PAGE.replace(
                "{{redirect}}",
                escape(redirect_to),
            ).replace(
                "{{error}}",
                '<div class="error">Incorrect password</div>',
            )
            return aiohttp.web.Response(text=html, content_type="text/html", status=403)

        redirect_to = request.query.get("redirect", "/sessions")
        html = _LOGIN_PAGE.replace("{{redirect}}", escape(redirect_to)).replace("{{error}}", "")
        return aiohttp.web.Response(text=html, content_type="text/html")

    async def handle_logout(self, _request: aiohttp.web.Request) -> aiohttp.web.Response:
        """Clear the auth cookie."""
        response = aiohttp.web.HTTPFound("/auth/login")
        response.del_cookie(_COOKIE_NAME)
        raise response


# ---------------------------------------------------------------------------
# Setup helper
# ---------------------------------------------------------------------------


def _load_jwt_secret(loop: asyncio.AbstractEventLoop) -> str | None:
    """Load the dashboard JWT secret from GCP Secret Manager or environment.

    Returns `None` if no secret is configured (JWT auth will be disabled).
    """
    try:
        secret = loop.run_until_complete(GcpSecretAccessor.get_secret("dashboard-jwt-secret", "DASHBOARD_JWT_SECRET"))
        _LOGGER.info("Dashboard JWT authentication enabled")
    except ValueError:
        _LOGGER.info("DASHBOARD_JWT_SECRET not set — JWT auth disabled")
        return None
    else:
        return secret


def setup_auth(app: aiohttp.web.Application, loop: asyncio.AbstractEventLoop) -> LogViewerAuth | None:
    """Set up password auth on the given aiohttp app.

    Reads the password from `LOG_VIEWER_PASSWORD` env var or GCP Secret Manager (`log-viewer-password`). If neither
    is available, auth falls back to a default password.

    Also loads `DASHBOARD_JWT_SECRET` for JWT-based dashboard access.

    Returns the `LogViewerAuth` instance, or `None` if not configured.
    """
    jwt_secret = _load_jwt_secret(loop)

    try:
        password = loop.run_until_complete(GcpSecretAccessor.get_secret("log-viewer-password", "LOG_VIEWER_PASSWORD"))
        auth = LogViewerAuth(password, jwt_secret=jwt_secret)
        _LOGGER.info("Log viewer authentication enabled (custom password)")
    except ValueError:
        _LOGGER.info("LOG_VIEWER_PASSWORD not set — using default password")
        auth = LogViewerAuth.from_hash(_DEFAULT_PASSWORD_HASH, jwt_secret=jwt_secret)

    app.middlewares.append(auth.middleware)
    app.router.add_route("*", "/auth/login", auth.handle_login)
    app.router.add_get("/auth/logout", auth.handle_logout)

    return auth
