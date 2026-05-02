"""Tests for SRT orchestration server session setup."""

import types
from collections.abc import Callable, Coroutine
from typing import Any, cast
from unittest.mock import MagicMock

import aiohttp.web
import pytest

pytest.importorskip("lightberry_srt_server")

from brains_server.server import srt_orchestration_server


class _FakeSession:
    """Minimal session test double."""

    def __init__(self, **_: object) -> None:
        self.session_logger = None
        self.session_logs_url: str | None = None

    async def start(self, log_writer: object | None = None) -> None:
        """Pretend to start the session."""


class _FakeWebRtcPeerConnection:
    """Minimal aiortc peer connection test double."""

    def __init__(self, *_: object, **__: object) -> None:
        self.localDescription = None
        self.connectionState = "new"
        self._callbacks: dict[str, object] = {}

    def on(self, event_name: str) -> Callable[[object], object]:
        def decorator(callback: object) -> object:
            self._callbacks[event_name] = callback
            return callback

        return decorator

    async def setRemoteDescription(self, _description: object) -> None:  # noqa: N802
        return None

    async def createAnswer(self) -> object:  # noqa: N802
        return types.SimpleNamespace(sdp="answer-sdp", type="answer")

    async def setLocalDescription(self, description: object) -> None:  # noqa: N802
        self.localDescription = description


class _FakeLogWriter:
    """Minimal log writer test double."""

    def __init__(self, _path: object) -> None:
        self.started = False

    def start(self) -> None:
        """Pretend to open the log file."""
        self.started = True

    def write_create_session_request(self, *args: object) -> None:
        """Pretend to log the create-session request."""


@pytest.mark.asyncio
async def test_handle_create_session_sets_logs_url_before_registering(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure fast SRT connections cannot race ahead of `session_logs_url` assignment."""

    register_calls: list[str] = []
    background_tasks: list[Coroutine[Any, Any, None]] = []

    async def fake_create_pipeline(_request: object) -> object:
        return object()

    async def fake_check_srt_session_is_connected(*args: object, **kwargs: object) -> None:
        return None

    def fake_create_task(coroutine: Coroutine[Any, Any, None]) -> object:
        background_tasks.append(coroutine)
        return MagicMock()

    server = object.__new__(srt_orchestration_server.OrchestrationServer)
    server.airtable_client = MagicMock()
    server.repositories = MagicMock()
    server.sessions = {}
    server.loop = MagicMock()
    server.http_port = 80
    server.ipv4_addresses = []
    server.ipv6_addresses = []
    server.create_pipeline = fake_create_pipeline
    server.check_srt_session_is_connected = fake_check_srt_session_is_connected
    server._select_srt_ip = lambda request: "136.109.43.215"

    def register_session(session_id: str, data_passphrase: str, video_passphrase: str) -> None:
        assert data_passphrase
        assert video_passphrase
        assert server.sessions[session_id].session_logs_url == (f"ws://136.109.43.215:80/sessions/{session_id}/logs/ws")
        register_calls.append(session_id)

    server.srt_server = types.SimpleNamespace(
        srt_data_port=1234,
        srt_video_port=5678,
        register_session=register_session,
    )

    async def request_json() -> dict[str, object]:
        return {
            "apiKey": "recDevice123",
            "robotInfo": {
                "robotManufacturer": "Unitree",
                "robotModel": "G1",
                "serialNumber": "serial-123",
            },
        }

    request = cast(
        aiohttp.web.Request,
        types.SimpleNamespace(
            json=request_json,
            headers={},
            transport=None,
            scheme="http",
        ),
    )

    monkeypatch.setattr(srt_orchestration_server, "SrtSession", _FakeSession)
    monkeypatch.setattr(srt_orchestration_server, "SessionLogger", lambda session_id, ws_loop: MagicMock())
    monkeypatch.setattr(srt_orchestration_server, "LogWriter", _FakeLogWriter)
    monkeypatch.setattr(srt_orchestration_server.asyncio, "create_task", fake_create_task)

    response = await srt_orchestration_server.OrchestrationServer.handle_create_session(server, request)

    assert response.status == 200
    assert len(register_calls) == 1

    for coroutine in background_tasks:
        await coroutine


@pytest.mark.asyncio
async def test_handle_webrtc_offer_returns_absolute_log_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure WebRTC session init returns the canonical direct log URL."""

    async def fake_create_pipeline(*_args: object, **_kwargs: object) -> object:
        return object()

    server = object.__new__(srt_orchestration_server.OrchestrationServer)
    server.airtable_client = MagicMock()
    server.repositories = MagicMock()
    server.sessions = {}
    server.loop = MagicMock()
    server.http_port = 9000
    server.ipv4_addresses = []
    server.ipv6_addresses = []
    server.create_pipeline = fake_create_pipeline
    server._select_srt_ip = lambda request: "34.105.53.78"

    async def request_json() -> dict[str, object]:
        return {
            "sdp": "offer-sdp",
            "type": "offer",
            "createSessionRequest": {
                "apiKey": "recDevice123",
            },
        }

    def fake_session_description(**kwargs: str) -> object:
        return types.SimpleNamespace(sdp=kwargs["sdp"], type=kwargs["type"])

    request = cast(
        aiohttp.web.Request,
        types.SimpleNamespace(
            json=request_json,
            headers={"Origin": "https://dashboard.lightberry.com"},
            transport=None,
            scheme="https",
        ),
    )

    monkeypatch.setattr(srt_orchestration_server, "RTCPeerConnection", _FakeWebRtcPeerConnection)
    monkeypatch.setattr(srt_orchestration_server, "RTCSessionDescription", fake_session_description)
    monkeypatch.setattr(srt_orchestration_server, "SessionLogger", lambda session_id, ws_loop: MagicMock())
    monkeypatch.setattr(srt_orchestration_server, "WebRtcSession", _FakeSession)

    response = await srt_orchestration_server.OrchestrationServer.handle_webrtc_session_offer(server, request)

    assert response.status == 200
    assert response.text is not None
    assert '"log_url": "ws://34.105.53.78:9000/sessions/' in response.text


def test_build_session_logs_url_prefers_ipv4_over_ipv6() -> None:
    """Ensure dashboard log URLs prefer IPv4 when both public IP families exist."""

    server = object.__new__(srt_orchestration_server.OrchestrationServer)
    server.http_port = 80
    server.ipv4_addresses = ["34.105.53.78"]
    server.ipv6_addresses = ["2600:1900:4040:663:0:1e::"]
    server._select_srt_ip = lambda request: "2600:1900:4040:663:0:1e::"

    request = cast(aiohttp.web.Request, types.SimpleNamespace(headers={}, transport=None))

    assert (
        srt_orchestration_server.OrchestrationServer._build_session_logs_url(server, request, "sess_123")
        == "ws://34.105.53.78:80/sessions/sess_123/logs/ws"
    )
