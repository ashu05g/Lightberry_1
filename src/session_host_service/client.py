"""Typed HTTP client for orchestrators calling a session host."""

import json
import logging
from typing import Any, Final

import aiohttp
from pydantic import ValidationError

from session_host_service.models import (
    ListSessionsResponse,
    SessionHostCreateRequest,
    SessionHostCreateResponse,
)

_LOGGER = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_SECONDS: Final[float] = 125.0


class SessionHostCreateError(Exception):
    """Session host `POST /create` did not yield a usable `SessionHostCreateResponse`."""


class SessionHostHttpError(SessionHostCreateError):
    """Session host returned a non-success HTTP status."""

    def __init__(self, http_status: int, *, error_body: dict[str, Any] | None = None) -> None:
        self.http_status = http_status
        self.error_body = error_body
        super().__init__(f"Session host returned HTTP {http_status}")


class SessionHostResponseParseError(SessionHostCreateError):
    """HTTP 200 body could not be parsed as `SessionHostCreateResponse`."""


def _try_parse_json_object(body_bytes: bytes) -> dict[str, Any] | None:
    try:
        text = body_bytes.decode("utf-8")
        obj = json.loads(text)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


async def call_session_host_create(
    http_session: aiohttp.ClientSession,
    *,
    session_host_base_url: str,
    body: SessionHostCreateRequest,
    trace_headers: dict[str, str],
) -> SessionHostCreateResponse:
    """POST `/create` on the session host and return a validated success body.

    Raises:
        aiohttp.ClientError: Transport failure reaching the host.
        SessionHostHttpError: Non-success HTTP status (optional `error_body` JSON object).
        SessionHostResponseParseError: Success status but body is not a valid response model.
    """
    url = f"{session_host_base_url.rstrip('/')}/create"
    try:
        async with http_session.post(
            url,
            json=body.model_dump(mode="json", exclude_none=True),
            headers=trace_headers,
        ) as response:
            body_bytes = await response.read()
            if response.status != 200:
                raise SessionHostHttpError(
                    response.status,
                    error_body=_try_parse_json_object(body_bytes),
                )
            try:
                return SessionHostCreateResponse.model_validate_json(body_bytes)
            except (ValidationError, ValueError) as error:
                raise SessionHostResponseParseError(
                    "Session host returned a body that is not a valid SessionHostCreateResponse",
                ) from error
    except aiohttp.ClientError:
        _LOGGER.exception("Session host POST %s failed", url)
        raise


async def call_session_host_list(
    http_session: aiohttp.ClientSession,
    *,
    session_host_base_url: str,
    trace_headers: dict[str, str],
) -> ListSessionsResponse:
    """GET `/list` on the session host and return a validated body.

    Raises:
        aiohttp.ClientError: Transport failure reaching the host.
        SessionHostHttpError: Non-success HTTP status (optional `error_body` JSON object).
        SessionHostResponseParseError: Success status but body is not a valid `ListSessionsResponse`.
    """
    url = f"{session_host_base_url.rstrip('/')}/list"
    try:
        async with http_session.get(url, headers=trace_headers) as response:
            body_bytes = await response.read()
            if response.status != 200:
                raise SessionHostHttpError(
                    response.status,
                    error_body=_try_parse_json_object(body_bytes),
                )
            try:
                return ListSessionsResponse.model_validate_json(body_bytes)
            except (ValidationError, ValueError) as error:
                raise SessionHostResponseParseError(
                    "Session host returned a body that is not a valid ListSessionsResponse",
                ) from error
    except aiohttp.ClientError:
        _LOGGER.exception("Session host GET %s failed", url)
        raise
