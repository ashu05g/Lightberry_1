"""Live session log streaming infrastructure.

Provides a per-session logger that streams structured events to connected
WebSocket clients. Two modes are supported:

- **Append**: permanent log entries (decisions, final transcripts, etc.)
- **Stream-replace**: entries that update in place until finalized
  (e.g. interim STT transcripts, accumulating LLM response tokens).

For Task subclasses, set `slog_channel` on the class and use `self.logger`
— info/warning/error calls auto-forward to the HUD::

    class MyTask(Task):
        slog_channel = "llm"

        async def run(self, ...):
            self.logger.info("Processing: %s", text)  # Python log + HUD

For non-Task code, use the `Slog` context provider directly::

    from brains_server.brains.shared_context import Slog as slog

    slog.event("stt", "Final transcript: Hello world")
"""

import asyncio
import contextlib
import json
import time
from collections import deque
from collections.abc import Callable, Generator
from typing import Any

import aiohttp.web
from opentelemetry import trace

# ---------------------------------------------------------------------------
# SessionLogger
# ---------------------------------------------------------------------------

#: Default capacity of the ring buffer (number of entries kept for replay).
_DEFAULT_BUFFER_SIZE = 2000


def populate_span_information(entry: dict[str, Any]) -> None:
    """Populate information about the current span."""
    current_span = trace.get_current_span()
    context = current_span.get_span_context()
    if current_span.is_recording() and context.is_valid:
        entry["trace_id"] = format(context.trace_id, "032x")
        entry["span_id"] = format(context.span_id, "016x")


class SessionLogger:
    """Per-session logger that buffers entries and broadcasts to WebSocket clients.

    All public methods (`event`, `stream`) are **synchronous** and safe to
    call from any thread. Broadcasting to WebSocket clients is dispatched to the
    aiohttp event loop via `run_coroutine_threadsafe`.

    Thread safety: `_clients` is only mutated on the aiohttp event loop.
    `_buffer` and `_active_streams` rely on CPython GIL atomicity for
    individual operations (append, get, pop).
    """

    def __init__(
        self, session_id: str, ws_loop: asyncio.AbstractEventLoop, buffer_size: int = _DEFAULT_BUFFER_SIZE
    ) -> None:
        self.session_id = session_id
        self._ws_loop = ws_loop
        self._buffer: deque[dict[str, Any]] = deque(maxlen=buffer_size)
        self._active_streams: dict[str, dict[str, Any]] = {}
        self._clients: set[aiohttp.web.WebSocketResponse] = set()
        self.has_clients = False
        #: True when the dashboard (or another HTTP poller) has requested video frames.
        self.video_requested = False
        #: True once the session has ended (robot disconnected).
        self.ended = False
        #: True if the user clicked "Save" — prevents deferred cleanup.
        self.saved = False
        #: Wall-clock time when the session ended.
        self.ended_at: float | None = None
        #: Most recent base64-encoded JPEG frame (for replay to new clients).
        self.latest_frame: str | None = None

    # -- public API (called from any thread) --------------------------------

    def event(self, channel: str, message: str) -> None:
        """Append a permanent log entry."""
        entry = {"ch": channel, "t": time.time(), "msg": message}
        populate_span_information(entry)
        self._buffer.append(entry)
        self._broadcast(entry)

    def stream(self, channel: str, message: str | None) -> None:
        """Create/update a streaming entry, or finalize it (`message=None`).

        While a stream channel is active, new messages replace the previous value on connected clients. Finalizing
        freezes the current value in the log history and allows a fresh stream on the same channel later.
        """
        if message is None:
            # Finalize: remove from active streams
            self._active_streams.pop(channel, None)
            entry = {"ch": channel, "t": time.time(), "msg": None, "s": True}
            populate_span_information(entry)
            self._buffer.append(entry)
            self._broadcast(entry)
        else:
            entry = {"ch": channel, "t": time.time(), "msg": message, "s": True}
            populate_span_information(entry)
            if channel in self._active_streams:
                # Update the existing buffer entry in place
                self._active_streams[channel].update(entry)
            else:
                self._active_streams[channel] = entry
                self._buffer.append(entry)
            self._broadcast(entry)

    @contextlib.contextmanager
    def streaming(self, channel: str) -> Generator[Callable[[str], None]]:
        """Context manager for a streaming log entry.

        Yields a callable that updates the stream. The stream is automatically finalized when the context exits
        (including on exceptions).

        Usage::
            with logger.streaming("llm_stream") as update:
                update("partial text...")
        """
        try:
            yield lambda message: self.stream(channel, message)
        finally:
            self.stream(channel, None)

    def video_frame(self, base64_jpeg: str) -> None:
        """Broadcast a video frame to connected clients.

        The frame is stored for replay to newly connecting clients but is NOT appended to the text ring buffer.
        """
        self.latest_frame = base64_jpeg
        self._broadcast({"_video": True, "img": base64_jpeg})

    def mark_ended(self) -> None:
        """Mark the session as ended. The buffer is preserved for replay."""
        self.ended = True
        self.ended_at = time.time()

    def mark_saved(self) -> None:
        """Mark the logs as saved — prevents deferred cleanup."""
        self.saved = True

    # -- WebSocket client management (called from aiohttp event loop) -------

    def add_client(self, ws: aiohttp.web.WebSocketResponse) -> None:
        """Register a new WebSocket client. Must be called from the aiohttp event loop."""
        self._clients.add(ws)
        self.has_clients = True

    def remove_client(self, ws: aiohttp.web.WebSocketResponse) -> None:
        """Unregister a WebSocket client. Must be called from the aiohttp event loop."""
        self._clients.discard(ws)
        self.has_clients = bool(self._clients)

    def get_replay_entries(self) -> list[dict[str, Any]]:
        """Return all buffered entries for replay to a newly connected client."""
        return list(self._buffer)

    def close_all_clients(self) -> None:
        """Close all connected WebSocket clients (thread-safe).

        Dispatches the actual close operations to the aiohttp event loop so that `_clients` is only ever mutated from
        that loop.
        """
        with contextlib.suppress(RuntimeError):
            asyncio.run_coroutine_threadsafe(self._close_all_clients(), self._ws_loop)

    async def _close_all_clients(self) -> None:
        """Close all clients — runs on the aiohttp event loop."""
        for ws in list(self._clients):
            with contextlib.suppress(Exception):
                await ws.close(code=aiohttp.WSCloseCode.GOING_AWAY, message=b"session ended")
        self._clients.clear()
        self.has_clients = False

    # -- internals ----------------------------------------------------------

    def _broadcast(self, entry: dict[str, Any]) -> None:
        """Send an entry to all connected clients.

        This is safe to call from any thread — the actual WebSocket send is dispatched to the aiohttp event loop.
        """
        if not self.has_clients:
            return

        payload = json.dumps(entry)
        with contextlib.suppress(RuntimeError):
            asyncio.run_coroutine_threadsafe(self._send_to_all(payload), self._ws_loop)

    async def _send_to_all(self, payload: str) -> None:
        """Send *payload* to every connected WebSocket client.

        Runs on the aiohttp event loop. Clients that have disconnected are silently removed.
        """
        dead: list[aiohttp.web.WebSocketResponse] = []
        for ws in self._clients:
            try:
                await ws.send_str(payload)
            except (ConnectionResetError, RuntimeError):
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)
        self.has_clients = bool(self._clients)
