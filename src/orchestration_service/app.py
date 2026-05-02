"""aiohttp application for the cloud session orchestrator."""

import asyncio
import contextlib
import ipaddress
import json
import logging
import time
from pathlib import Path
from typing import Final

import aiohttp
import aiohttp.web
from google.api_core import exceptions as google_api_exceptions
from google.protobuf import json_format
from ulid import ULID

from lightberry.v1 import cloud_interface_pb2
from lightberry_service_utilities.aiohttp_service import BaseHttpService
from lightberry_service_utilities.http_trace import inject_trace_context_headers
from orchestration_service.session_host_registry import (
    SessionHostRecord,
    SessionHostRegistry,
    pick_session_host_packed,
)
from orchestration_service.session_host_sources import resolve_session_host_records
from orchestration_service.ui import render_status_page
from session_host_service.client import (
    SessionHostHttpError,
    SessionHostResponseParseError,
    call_session_host_create,
    call_session_host_list,
)
from session_host_service.models import (
    ListSessionsResponse,
    SessionHostCreateRequest,
    SessionHostCreateResponse,
)

DEFAULT_OTEL_SERVICE_NAME: Final = "orchestration-service"

_LOGGER = logging.getLogger(__name__)

#: Path to favicon.
_LIGHTBERRY_LOGO_SVG_PATH: Final = Path(__file__).resolve().parent / "static" / "lightberry-logo.svg"

#: Session count cache time-to-live in seconds.
_SESSION_COUNT_CACHE_TTL_SECONDS: Final = 2.0

#: Background host refresh interval in seconds.
_SESSION_HOST_REFRESH_INTERVAL_SECONDS: Final = 300.0


def cors_headers(request: aiohttp.web.Request) -> dict[str, str]:
    """Return CORS headers if the request Origin is in the allowlist.

    Allows:
    - Exact matches against `ALLOWED_ORIGINS`
    - Any `*.vercel.app` origin (for Vercel preview deployments)
    """
    origin = request.headers.get("Origin", "")
    headers = {"Vary": "Origin"}
    if origin == "https://dashboard.lightberry.com" or "vercel.app" in origin or origin.startswith("http://localhost:"):
        headers["Access-Control-Allow-Origin"] = origin
    return headers


def _parse_ip_address(address: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Parse an IP address from a string."""
    try:
        return ipaddress.ip_address(address)
    except ValueError:
        return None


def _extract_robot_availability_zone(raw: dict[str, object]) -> str | None:
    """Read the optional `robot_availability_zone` field from a request body."""
    zone_raw = raw.get("robot_availability_zone")
    if isinstance(zone_raw, str) and zone_raw.strip():
        return zone_raw.strip()
    return None


class OrchestrationService(BaseHttpService):
    """HTTP surface and session-host client for the orchestrator process."""

    def __init__(
        self,
        app: aiohttp.web.Application,
        *,
        session_host_registry: SessionHostRegistry,
        max_sessions_per_host: int = 10,
        cli_session_host_base_urls: list[str] | None = None,
        running_on_gcp: bool = False,
        session_host_instance_group_prefix: str = "",
        session_host_http_port: int = 80,
        session_host_refresh_interval_seconds: float = _SESSION_HOST_REFRESH_INTERVAL_SECONDS,
    ) -> None:
        super().__init__(app, otel_service_name=DEFAULT_OTEL_SERVICE_NAME)
        if session_host_refresh_interval_seconds <= 0:
            raise ValueError("session host refresh interval must be positive")
        self._session_host_registry = session_host_registry
        self._max_sessions_per_host = max_sessions_per_host
        self._cli_session_host_base_urls = tuple(cli_session_host_base_urls or ())
        self._running_on_gcp = running_on_gcp
        self._session_host_instance_group_prefix = session_host_instance_group_prefix
        self._session_host_http_port = session_host_http_port
        self._session_host_refresh_interval_seconds = session_host_refresh_interval_seconds
        self._session_host_refresh_task: asyncio.Task[None] | None = None
        self._session_count_by_host_url: dict[str, int] = {}
        self._session_count_cache_valid_until_monotonic = 0.0
        self._session_count_refresh_lock = asyncio.Lock()
        app.router.add_get("/", self.handle_index_page)
        app.router.add_get("/favicon.svg", self.handle_favicon)
        app.router.add_post("/create_session", self.handle_create_session)
        app.router.add_post("/webrtc/offer", self.handle_webrtc_offer)
        app.router.add_route("OPTIONS", "/webrtc/offer", self.handle_webrtc_cors_preflight)

    async def on_start(self, app: aiohttp.web.Application) -> None:
        """Run initial discovery and start background refresh when configured."""
        await super().on_start(app)
        await self._refresh_known_session_hosts_once()
        if not self._running_on_gcp or self._cli_session_host_base_urls:
            return
        self._session_host_refresh_task = asyncio.create_task(
            self._run_session_host_refresh_loop(),
            name="orchestration-service-host-refresh",
        )

    async def on_stop(self, app: aiohttp.web.Application) -> None:
        """Stop background session host refresh task."""
        if self._session_host_refresh_task is None:
            return
        self._session_host_refresh_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._session_host_refresh_task
        self._session_host_refresh_task = None
        await super().on_stop(app)

    async def _run_session_host_refresh_loop(self) -> None:
        """Periodically refresh discovered session hosts in the background."""
        while True:
            await asyncio.sleep(self._session_host_refresh_interval_seconds)
            await self._refresh_known_session_hosts_once()

    async def _refresh_known_session_hosts_once(self) -> None:
        """Refresh discovered hosts and keep cached session counts in sync."""
        try:
            refreshed_hosts = tuple(
                await resolve_session_host_records(
                    cli_session_host_base_urls=list(self._cli_session_host_base_urls),
                    running_on_gcp=self._running_on_gcp,
                    session_host_instance_group_prefix=self._session_host_instance_group_prefix,
                    session_host_http_port=self._session_host_http_port,
                ),
            )
        except RuntimeError:
            _LOGGER.exception("Failed to read GCP metadata for session host discovery refresh")
            return
        except google_api_exceptions.GoogleAPICallError:
            _LOGGER.exception("GCP Compute Engine API error during session host discovery refresh")
            return
        except Exception:
            _LOGGER.exception("Background session host discovery refresh failed")
            return

        self._session_host_registry.update_hosts(refreshed_hosts)
        known_host_urls = {host.base_url for host in refreshed_hosts}
        self._session_count_by_host_url = {
            host_url: session_count
            for host_url, session_count in self._session_count_by_host_url.items()
            if host_url in known_host_urls
        }
        self._session_count_cache_valid_until_monotonic = 0.0
        _LOGGER.info("Refreshed session hosts: %s hosts", len(refreshed_hosts))

    async def handle_favicon(self, _request: aiohttp.web.Request) -> aiohttp.web.FileResponse:
        """Return the service favicon."""
        return aiohttp.web.FileResponse(path=_LIGHTBERRY_LOGO_SVG_PATH)

    async def _session_host_row(
        self,
        http_session: aiohttp.ClientSession,
        host: SessionHostRecord,
    ) -> tuple[SessionHostRecord, ListSessionsResponse | None, str | None]:
        """Fetch `/list` from one session host or capture a human-readable error."""
        try:
            body = await call_session_host_list(
                http_session,
                session_host_base_url=host.base_url,
                trace_headers=inject_trace_context_headers(),
            )
        except aiohttp.ClientError as error:
            return (host, None, f"Failed to reach session host: {error}")
        except SessionHostHttpError as error:
            detail = json.dumps(error.error_body) if error.error_body is not None else f"HTTP {error.http_status}"
            return (host, None, f"Session host error: {detail}")
        except SessionHostResponseParseError as error:
            return (host, None, str(error))
        return (host, body, None)

    async def _session_count_on_host(
        self,
        http_session: aiohttp.ClientSession,
        host: SessionHostRecord,
    ) -> tuple[str, int | None]:
        """Return session count from `GET /list`, or None if the host is unreachable."""
        try:
            body = await call_session_host_list(
                http_session,
                session_host_base_url=host.base_url,
                trace_headers=inject_trace_context_headers(),
            )
        except aiohttp.ClientError as error:
            _LOGGER.warning("Could not list sessions on %s: %s", host.base_url, error)
            return (host.base_url, None)
        except SessionHostHttpError as error:
            _LOGGER.warning(
                "Could not list sessions on %s: HTTP %s",
                host.base_url,
                error.http_status,
            )
            return (host.base_url, None)
        except SessionHostResponseParseError as error:
            _LOGGER.warning("Could not list sessions on %s: %s", host.base_url, error)
            return (host.base_url, None)
        return (host.base_url, len(body.sessions))

    async def handle_index_page(self, request: aiohttp.web.Request) -> aiohttp.web.Response:
        """HTML page listing configured session hosts and sessions reported by each."""
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15.0)) as http_session:
            rows = await asyncio.gather(
                *(self._session_host_row(http_session, host) for host in self._session_host_registry.all_hosts()),
            )
        active_session_ids: set[str] = set()
        for host, list_body, _error in rows:
            if list_body is None:
                continue
            self._session_count_by_host_url[host.base_url] = len(list_body.sessions)
            active_session_ids.update(session.session_id for session in list_body.sessions)
        self._session_host_registry.reconcile_recorded_assignments(active_session_ids)
        page = render_status_page(
            rows,
            recorded_assignments=self._session_host_registry.recorded_assignments(),
        )
        response = aiohttp.web.Response(text=page, content_type="text/html", charset="utf-8")
        if (refresh := request.query.get("refresh")) is not None:
            try:
                seconds = max(1, min(int(refresh), 3600))
            except ValueError:
                pass
            else:
                response.headers["Refresh"] = str(seconds)
        return response

    async def _session_count_by_url_for_candidates(
        self,
        http_session: aiohttp.ClientSession,
        candidates: tuple[SessionHostRecord, ...],
    ) -> dict[str, int]:
        """Return session counts for candidates, refreshing cache when stale."""
        now = time.monotonic()
        cache_stale = now >= self._session_count_cache_valid_until_monotonic
        missing_candidate = any(host.base_url not in self._session_count_by_host_url for host in candidates)
        if cache_stale or missing_candidate:
            async with self._session_count_refresh_lock:
                now = time.monotonic()
                cache_stale = now >= self._session_count_cache_valid_until_monotonic
                missing_candidate = any(host.base_url not in self._session_count_by_host_url for host in candidates)
                if cache_stale or missing_candidate:
                    count_pairs = await asyncio.gather(
                        *(self._session_count_on_host(http_session, host) for host in candidates),
                    )
                    for host_url, session_count in count_pairs:
                        if session_count is None:
                            self._session_count_by_host_url.pop(host_url, None)
                            continue
                        self._session_count_by_host_url[host_url] = session_count
                    self._session_count_cache_valid_until_monotonic = now + _SESSION_COUNT_CACHE_TTL_SECONDS
        return {
            host.base_url: self._session_count_by_host_url[host.base_url]
            for host in candidates
            if host.base_url in self._session_count_by_host_url
        }

    async def handle_create_session(self, request: aiohttp.web.Request) -> aiohttp.web.Response:
        """Assign a session ID, forward creation to a session host, return credentials to the robot."""
        try:
            raw = await request.json()
        except json.JSONDecodeError, TypeError, ValueError:
            return self.json_error("Invalid JSON body", status=400)

        if not isinstance(raw, dict):
            return self.json_error("Request body must be a JSON object", status=400)

        create_session_request = cloud_interface_pb2.CreateSessionRequest()
        try:
            json_format.ParseDict(raw, create_session_request, ignore_unknown_fields=True)
        except json_format.ParseError as parse_error:
            return self.json_error(f"Invalid create session request: {parse_error}", status=400)

        robot_availability_zone = _extract_robot_availability_zone(raw)

        session_create_request = SessionHostCreateRequest(
            session_id=f"sess_{ULID()}",
            create_session_request=json_format.MessageToDict(create_session_request, preserving_proto_field_name=True),
            version=None,  # TODO: Allow devices to specify a version
        )
        assignment = await self._assign_session_to_host(
            body=session_create_request,
            robot_availability_zone=robot_availability_zone,
        )
        if isinstance(assignment, aiohttp.web.Response):
            return assignment
        chosen_host, session_host_response = assignment

        create_session_response = dict(session_host_response.create_session_response)
        srt_host = self._select_srt_host(
            request,
            chosen_host=chosen_host,
        )
        # Temporary hack to support IPv6 client in lightberry-lite
        create_session_response["srt_host"] = "127.0.0.1" if srt_host == "::1" else srt_host

        return aiohttp.web.Response(
            body=json.dumps(create_session_response, indent=2),
            content_type="application/json",
        )

    async def handle_webrtc_cors_preflight(self, request: aiohttp.web.Request) -> aiohttp.web.Response:
        """Handle CORS preflight requests for the WebRTC offer endpoint."""
        return aiohttp.web.Response(
            status=204,
            headers={
                **cors_headers(request),
                "Access-Control-Allow-Methods": "POST, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type",
                "Access-Control-Max-Age": "86400",
            },
        )

    async def handle_webrtc_offer(self, request: aiohttp.web.Request) -> aiohttp.web.Response:
        """Forward an SDP offer from a WebRTC client to a chosen session host and return the answer."""
        cors = cors_headers(request)

        def _error(message: str, status: int) -> aiohttp.web.Response:
            response = self.json_error(message, status=status)
            response.headers.update(cors)
            return response

        try:
            raw = await request.json()
        except json.JSONDecodeError, TypeError, ValueError, aiohttp.ContentTypeError:
            return _error("Invalid JSON body", 400)

        if not isinstance(raw, dict):
            return _error("Request body must be a JSON object", 400)

        offer_sdp = raw.get("sdp")
        offer_type = raw.get("type")
        if not isinstance(offer_sdp, str) or not offer_sdp:
            return _error("Missing or empty 'sdp' field", 400)
        if offer_type != "offer":
            return _error("Field 'type' must be 'offer'", 400)

        create_session_request_raw = raw.get("createSessionRequest") or raw.get("create_session_request")
        if not isinstance(create_session_request_raw, dict):
            return _error("Missing 'createSessionRequest' object", 400)

        create_session_request = cloud_interface_pb2.CreateSessionRequest()
        try:
            json_format.ParseDict(create_session_request_raw, create_session_request, ignore_unknown_fields=True)
        except json_format.ParseError as parse_error:
            return _error(f"Invalid create session request: {parse_error}", 400)

        robot_availability_zone = _extract_robot_availability_zone(raw)

        session_id = f"sess_{ULID()}"
        session_create_request = SessionHostCreateRequest(
            session_id=session_id,
            create_session_request=json_format.MessageToDict(create_session_request, preserving_proto_field_name=True),
            version=None,  # TODO: Allow devices to specify a version
            protocol="webrtc",
            sdp=offer_sdp,
        )
        assignment = await self._assign_session_to_host(
            body=session_create_request,
            robot_availability_zone=robot_availability_zone,
        )
        if isinstance(assignment, aiohttp.web.Response):
            assignment.headers.update(cors)
            return assignment
        _, session_host_response = assignment

        if not session_host_response.sdp:
            return _error("Session host did not return an SDP answer", 502)

        create_session_response = dict(session_host_response.create_session_response)
        response_body: dict[str, object] = {
            **create_session_response,
            "sdp": session_host_response.sdp,
            "type": "answer",
            "session_id": create_session_response.get("session_id", session_id),
        }
        return aiohttp.web.json_response(response_body, headers=cors)

    async def _assign_session_to_host(
        self,
        *,
        body: SessionHostCreateRequest,
        robot_availability_zone: str | None,
    ) -> tuple[SessionHostRecord, SessionHostCreateResponse] | aiohttp.web.Response:
        """Pick a session host, POST `/create`, and update the cached session count.

        Returns either `(chosen_host, response)` on success or an `aiohttp.web.Response`
        carrying the appropriate error status.
        """
        candidates = self._session_host_registry.hosts_for_robot_availability_zone(
            robot_availability_zone,
        )
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60.0)) as http_session:
                session_count_by_url = await self._session_count_by_url_for_candidates(http_session, candidates)
                if not session_count_by_url:
                    return self.json_error(
                        "No reachable session hosts in the selected pool",
                        status=502,
                    )
                reachable = tuple(host for host in candidates if host.base_url in session_count_by_url)
                chosen_host = pick_session_host_packed(
                    candidates=reachable,
                    session_count_by_url=session_count_by_url,
                    max_sessions_per_host=self._max_sessions_per_host,
                )
                chosen_host_base_url = chosen_host.base_url
                session_host_response = await call_session_host_create(
                    http_session,
                    session_host_base_url=chosen_host_base_url,
                    body=body,
                    trace_headers=inject_trace_context_headers(),
                )
                self._session_count_by_host_url[chosen_host_base_url] = (
                    self._session_count_by_host_url.get(chosen_host_base_url, 0) + 1
                )
        except aiohttp.ClientError:
            _LOGGER.exception("Failed to reach session host")
            return self.json_error("Failed to reach session host", status=502)
        except SessionHostHttpError as http_error:
            _LOGGER.exception("Error communicating with session host")
            return self.json_error(f"Session host error (HTTP {http_error.http_status})", status=502)
        except SessionHostResponseParseError as parse_error:
            return self.json_error(str(parse_error), status=502)

        self._session_host_registry.record_session_assignment(
            body.session_id,
            chosen_host_base_url,
        )
        return chosen_host, session_host_response

    def _select_srt_host(self, request: aiohttp.web.Request, *, chosen_host: SessionHostRecord) -> str:
        """Pick the host that robots should use for SRT."""
        if self._running_on_gcp:
            if chosen_host.external_ip_v4:
                return chosen_host.external_ip_v4
            _LOGGER.warning("Selected session host has no external IPv4: %s", chosen_host.base_url)
            return ""

        if (host_header := request.headers.get("Host")) and _parse_ip_address(host_header) is not None:
            return host_header

        if request.transport and (server_ip_and_port := request.transport.get_extra_info("sockname")):
            return str(server_ip_and_port[0])

        return ""
