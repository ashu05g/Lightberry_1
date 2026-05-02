"""HTTP/WebSocket routes for the live session log viewer.

Registers routes for:
- `/sessions`              — list of active and recently ended sessions
- `/sessions/{id}/logs`    — log viewer page
- `/sessions/{id}/logs/ws` — WebSocket stream of live log entries
- `/sessions/{id}/logs/save` — mark logs as saved (prevents cleanup)
- `/logs.js`               — log viewer client JS
- `/api/sessions`          — JSON API listing sessions (for dashboard)
- `/sessions/{id}/logs/poll` — HTTP polling endpoint for log entries (dashboard proxy)
- `/sessions/{id}/logs/enable-video` — enable video frame encoding (dashboard calls before polling)
"""

import datetime
import json
import logging
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING

import aiohttp.web

from brains_server.server.cors import cors_headers

if TYPE_CHECKING:
    from brains_server.logging.session_logger import SessionLogger
    from brains_server.server.server_base import ServerBase

_LOGGER = logging.getLogger(__name__)

_UI_DIRECTORY = Path(__file__).parent.parent / "ui"

#: Sessions list HTML template (loaded once at import time).
_SESSIONS_PAGE = (_UI_DIRECTORY / "sessions.html").read_text()


def setup_log_routes(
    app: aiohttp.web.Application,
    server: ServerBase,
) -> None:
    """Register all log-viewer routes on *app*.

    Args:
        app: The aiohttp application to register routes on.
        server: The server instance (used to look up sessions and loggers).
    """
    logs_html_path = _UI_DIRECTORY / "logs.html"
    logs_js_path = _UI_DIRECTORY / "logs.js"

    handler = _LogRouteHandler(server, logs_html_path, logs_js_path)

    app.router.add_get("/sessions", handler.handle_sessions_list)
    app.router.add_get("/sessions/{session_id}/logs", handler.handle_logs_viewer)
    app.router.add_get("/sessions/{session_id}/logs/ws", handler.handle_logs_ws)
    app.router.add_post("/sessions/{session_id}/logs/save", handler.handle_logs_save)
    app.router.add_get("/logs.js", handler.handle_logs_js)
    app.router.add_get("/sessions/{session_id}/logs/poll", handler.handle_logs_poll)
    app.router.add_route("OPTIONS", "/sessions/{session_id}/logs/poll", handler.handle_api_cors_preflight)
    app.router.add_post("/sessions/{session_id}/logs/enable-video", handler.handle_enable_video)
    app.router.add_route("OPTIONS", "/sessions/{session_id}/logs/enable-video", handler.handle_api_cors_preflight)
    app.router.add_get("/api/sessions", handler.handle_api_sessions)
    app.router.add_route("OPTIONS", "/api/sessions", handler.handle_api_cors_preflight)


class _LogRouteHandler:
    """Encapsulates state and handlers for the log viewer routes."""

    def __init__(
        self,
        server: ServerBase,
        logs_html_path: Path,
        logs_js_path: Path,
    ) -> None:
        self._server = server
        self._logs_html_path = logs_html_path
        self._logs_js_path = logs_js_path

    def _get_session_logger(self, session_id: str) -> SessionLogger | None:
        """Look up a session logger from active or lingering sessions."""
        return self._server.get_all_session_loggers().get(session_id)

    # -- Sessions list -------------------------------------------------------

    async def handle_sessions_list(self, _request: aiohttp.web.Request) -> aiohttp.web.Response:
        """Serve a page listing active and recently ended sessions."""
        rows = ""
        # Active sessions
        for sid, session in self._server.sessions.items():
            created = escape(session.created_at.strftime("%H:%M:%S"))
            rows += (
                f"<tr>"
                f'<td class="session-id">{escape(sid[:8])}...</td>'
                f"<td>{created}</td>"
                f'<td><span class="status-active">active</span></td>'
                f'<td><a href="/sessions/{escape(sid)}/logs">logs</a></td>'
                f"</tr>"
            )
        # Ended sessions still lingering
        all_loggers = self._server.get_all_session_loggers()
        for sid, sl in all_loggers.items():
            if sid in self._server.sessions:
                continue  # already shown above
            ended_label = "saved" if sl.saved else "ended"
            if sl.ended_at:
                ended_time = escape(datetime.datetime.fromtimestamp(sl.ended_at, tz=datetime.UTC).strftime("%H:%M:%S"))
            else:
                ended_time = "\u2014"
            status_class = "status-saved" if sl.saved else "status-ended"
            rows += (
                f'<tr class="row-ended">'
                f'<td class="session-id">{escape(sid[:8])}...</td>'
                f"<td>{ended_time}</td>"
                f'<td><span class="{status_class}">{escape(ended_label)}</span></td>'
                f'<td><a href="/sessions/{escape(sid)}/logs">logs</a></td>'
                f"</tr>"
            )
        if not rows:
            rows = '<tr><td colspan="4" class="empty-message">No sessions</td></tr>'
        active = len(self._server.sessions)
        lingering = sum(1 for s in all_loggers if s not in self._server.sessions)
        total = active + lingering
        html = _SESSIONS_PAGE.replace("{{total}}", str(total)).replace("{{rows}}", rows)
        return aiohttp.web.Response(text=html, content_type="text/html")

    # -- JSON API for dashboard -----------------------------------------------

    async def handle_api_cors_preflight(self, request: aiohttp.web.Request) -> aiohttp.web.Response:
        """Handle CORS preflight requests for API endpoints."""
        return aiohttp.web.Response(
            status=204,
            headers={
                **cors_headers(request),
                "Access-Control-Allow-Methods": "GET, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type, Authorization",
                "Access-Control-Max-Age": "86400",
            },
        )

    async def handle_api_sessions(self, request: aiohttp.web.Request) -> aiohttp.web.Response:
        """Return a JSON list of active and recently ended sessions.

        Optionally filter by `?device_api_key=<key>`.
        """
        device_api_key_filter = request.query.get("device_api_key")
        sessions_list: list[dict[str, str | None]] = []

        # Active sessions
        for sid, session in self._server.sessions.items():
            api_key = session.pipeline_configuration.device_api_key
            if device_api_key_filter and api_key != device_api_key_filter:
                continue
            sessions_list.append(
                {
                    "session_id": sid,
                    "device_api_key": api_key,
                    "created_at": session.created_at.isoformat(),
                    "status": "active",
                    "ended_at": None,
                }
            )

        # Ended/lingering sessions
        all_loggers = self._server.get_all_session_loggers()
        for sid, sl in all_loggers.items():
            if sid in self._server.sessions:
                continue  # already included above

            # For lingering sessions we need to get the api key from
            # _lingering_sessions since the session object is still available.
            lingering_session = self._server.get_lingering_session(sid)
            api_key = lingering_session.pipeline_configuration.device_api_key if lingering_session else None
            if device_api_key_filter and api_key != device_api_key_filter:
                continue

            status = "saved" if sl.saved else "ended"
            ended_at = (
                datetime.datetime.fromtimestamp(sl.ended_at, tz=datetime.UTC).isoformat() if sl.ended_at else None
            )
            created_at = lingering_session.created_at.isoformat() if lingering_session else None
            sessions_list.append(
                {
                    "session_id": sid,
                    "device_api_key": api_key,
                    "created_at": created_at,
                    "status": status,
                    "ended_at": ended_at,
                }
            )

        return aiohttp.web.json_response({"sessions": sessions_list}, headers=cors_headers(request))

    # -- HTTP polling endpoint for dashboard proxy ----------------------------

    async def handle_logs_poll(self, request: aiohttp.web.Request) -> aiohttp.web.Response:
        """Return buffered log entries as JSON for HTTP polling.

        Accepts an optional `?after=<timestamp>` query parameter to return only entries newer than the given
        timestamp. Without it, the full replay buffer is returned (equivalent to a fresh WebSocket connect).

        Response shape::

            {
                "meta": {"ended": bool, "saved": bool},
                "entries": [{"ch": ..., "t": ..., "msg": ...}, ...],
                "latest_frame": "<base64 jpeg>" | null,
            }
        """
        session_id = request.match_info["session_id"]
        sl = self._get_session_logger(session_id)
        if sl is None:
            return aiohttp.web.json_response({"error": "Session not found"}, status=404, headers=cors_headers(request))

        after = request.query.get("after")
        entries = sl.get_replay_entries()

        if after:
            try:
                after_ts = float(after)
                entries = [e for e in entries if e.get("t", 0) > after_ts]
            except ValueError:
                pass

        return aiohttp.web.json_response(
            {
                "meta": {"ended": sl.ended, "saved": sl.saved},
                "entries": entries,
                "latest_frame": sl.latest_frame,
            },
            headers=cors_headers(request),
        )

    # -- Log viewer page -----------------------------------------------------

    async def handle_logs_viewer(self, request: aiohttp.web.Request) -> aiohttp.web.StreamResponse:
        """Serve the live logs HTML page for a session."""
        session_id = request.match_info["session_id"]
        if self._get_session_logger(session_id) is None:
            return aiohttp.web.json_response({"error": "Session not found"}, status=404)
        return aiohttp.web.FileResponse(self._logs_html_path)

    # -- WebSocket stream ----------------------------------------------------

    async def handle_logs_ws(self, request: aiohttp.web.Request) -> aiohttp.web.WebSocketResponse:
        """WebSocket endpoint that streams live log entries for a session.

        Auth note: the browser loads the HTML page first (which requires a valid auth cookie). The JS on that page
        then opens this WebSocket on the same origin, so the cookie is included automatically.
        """
        session_id = request.match_info["session_id"]
        sl = self._get_session_logger(session_id)
        if sl is None:
            ws = aiohttp.web.WebSocketResponse()
            await ws.prepare(request)
            await ws.close(code=aiohttp.WSCloseCode.POLICY_VIOLATION, message=b"session not found")
            return ws

        ws = aiohttp.web.WebSocketResponse(heartbeat=30.0)
        await ws.prepare(request)

        # Register first so no live events are missed between replay and registration.
        # The client may receive a few live events before the replay batch — that's fine,
        # the JS client clears state on each reconnect before processing messages.
        sl.add_client(ws)

        # Send session metadata so the client can show ended/saved state
        await ws.send_str(json.dumps({"_meta": True, "ended": sl.ended, "saved": sl.saved}))

        replay = sl.get_replay_entries()
        if replay:
            await ws.send_str(json.dumps(replay))

        # Send the latest video frame so new clients get an immediate snapshot
        if sl.latest_frame:
            await ws.send_str(json.dumps({"_video": True, "img": sl.latest_frame}))

        try:
            async for _message in ws:
                pass  # drain client messages to keep connection alive
        finally:
            sl.remove_client(ws)

        return ws

    # -- Save logs -----------------------------------------------------------

    async def handle_logs_save(self, request: aiohttp.web.Request) -> aiohttp.web.Response:
        """Mark a session's logs as saved so they persist indefinitely."""
        session_id = request.match_info["session_id"]
        sl = self._get_session_logger(session_id)
        if sl is None:
            return aiohttp.web.json_response({"error": "Session not found"}, status=404)
        sl.mark_saved()
        _LOGGER.info("Session %s logs saved by user", session_id)
        return aiohttp.web.json_response({"saved": True})

    # -- Enable video streaming -----------------------------------------------

    async def handle_enable_video(self, request: aiohttp.web.Request) -> aiohttp.web.Response:
        """Enable video frame encoding for a session.

        Called by the dashboard before polling to signal that video frames are wanted. Without this, JPEG encoding is
        skipped to avoid blocking the IO loop when nobody is watching.
        """
        session_id = request.match_info["session_id"]
        sl = self._get_session_logger(session_id)
        if sl is None:
            return aiohttp.web.json_response({"error": "Session not found"}, status=404, headers=cors_headers(request))
        sl.video_requested = True
        _LOGGER.info("Video streaming enabled for session %s", session_id)
        return aiohttp.web.json_response({"video_enabled": True}, headers=cors_headers(request))

    # -- Static JS -----------------------------------------------------------

    async def handle_logs_js(self, _request: aiohttp.web.Request) -> aiohttp.web.StreamResponse:
        """Serve the logs.js file (no-cache to avoid stale versions)."""
        resp = aiohttp.web.FileResponse(self._logs_js_path)
        resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        return resp
