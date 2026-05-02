"""Entrypoint for the Secure Reliable Transport (SRT)-based server implementation.

This server exposes an HTTP API for negotiating SRT sessions. Once a session is created the robot can connect to it
using the UDP-based SRT protocol. The server also provides a WebRTC-based debug viewer for monitoring the session.

For info on SRT see <https://github.com/Haivision/srt>.
"""

import argparse
import asyncio
import contextlib
import datetime
import functools
import ipaddress
import json
import logging
import multiprocessing.pool
import tempfile
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import aiohttp.web
import av
import av.error
import numpy as np
import numpy.typing as npt
from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
from dotenv import load_dotenv
from google.protobuf import json_format
from opentelemetry import metrics, trace
from ulid import ULID

import lightberry_srt_server
from brains_server.brains.message_types import TimestampedImage
from brains_server.brains.pipeline_configuration import PipelineConfiguration
from brains_server.external_services.open_telemetry import get_meter, get_tracer, set_up_opentelemetry_exporter
from brains_server.logging.log_upload import upload_session_log
from brains_server.logging.log_writer import LogWriter
from brains_server.logging.session_logger import SessionLogger
from brains_server.utils.data_types import ImageDataHWC, PcmAudioSamples

if TYPE_CHECKING:
    from brains_server.external_services.airtable import AirtableClient
from brains_server.platforms.common import get_ipv6_addresses
from brains_server.platforms.gcp import get_gcp_external_ipv4s
from brains_server.server.auth import setup_auth
from brains_server.server.cors import cors_headers
from brains_server.server.log_routes import setup_log_routes
from brains_server.server.server_base import ConnectionState, ServerBase
from brains_server.server.session import Session, ThreadedSession
from brains_server.server.webrtc import WebRtcSession
from brains_server.utils.debug_logging import setup_debug_logging
from lightberry.v1 import cloud_interface_pb2
from lightberry_service_utilities.gcp_environment import is_gcp_environment
from lightberry_srt_server import SrtStatistics

_LOGGER = logging.getLogger(__name__)
_TRACER = get_tracer()
_METER = get_meter()

#: Histogram for measuring session start latency.
_SESSION_START_LATENCY: metrics.Histogram = _METER.create_histogram(
    name="session.start.latency",
    description="Latency of starting a session",
    unit="s",
    explicit_bucket_boundaries_advisory=[i * 0.5 for i in range(1, 20)] + [10.0, 15.0, 20.0, 30.0],
)

#: Counter for tracking currently active sessions.
_ACTIVE_SESSIONS = _METER.create_gauge(
    name="session.active.count",
    description="Number of currently active sessions",
)

_SRT_STAT_GAUGE_DEFINITIONS: Final = {
    "data_round_trip_time_ms": ("Data round trip time", "ms"),
    "data_estimated_available_send_bandwidth_kbps": ("Estimated available data send bandwidth", "kbps"),
    "video_round_trip_time_ms": ("Video round trip time", "ms"),
    "video_estimated_available_send_bandwidth_kbps": ("Estimated available video send bandwidth", "kbps"),
}

_SRT_STAT_COUNTER_DEFINITIONS: Final = {
    "data_packets_sent": ("Total data packets sent", "1"),
    "data_packets_received": ("Total data packets received", "1"),
    "data_packets_sent_lost": ("Total data packets lost during sending", "1"),
    "data_packets_received_lost": ("Total data packets lost during receiving", "1"),
    "video_packets_sent": ("Total video packets sent", "1"),
    "video_packets_received": ("Total video packets received", "1"),
    "video_packets_sent_lost": ("Total video packets lost during sending", "1"),
    "video_packets_received_lost": ("Total video packets lost during receiving", "1"),
}


_SRT_STAT_GAUGES: Final = {
    stat_name: _METER.create_gauge(
        name=f"srt.{stat_name}",
        description=description,
        unit=unit,
    )
    for stat_name, (description, unit) in _SRT_STAT_GAUGE_DEFINITIONS.items()
}

_SRT_STAT_COUNTERS: Final = {
    stat_name: _METER.create_counter(
        name=f"srt.{stat_name}",
        description=description,
        unit=unit,
    )
    for stat_name, (description, unit) in _SRT_STAT_COUNTER_DEFINITIONS.items()
}

#: Path to the UI directory.
_UI_DIRECTORY: Final = Path(__file__).parent.parent / "ui"


class SrtConnection(lightberry_srt_server.SrtConnectionBase):
    """SRT connection."""

    def __init__(self, handle: int) -> None:
        super().__init__(handle)
        self.publish_audio_to_session_cb: Callable[[PcmAudioSamples], None] = lambda _: None
        self.publish_input_data_cb: Callable[[cloud_interface_pb2.RobotToCloudData], None] = lambda _: None
        self.publish_input_video_cb: Callable[[int, bytes, ImageDataHWC | None], None] = lambda _, __, ___: None
        self.h264_codec = av.CodecContext.create("h264", "r")

    def on_data_received(self, data: bytes) -> None:
        """Decode the received data and forward to the session."""
        try:
            robot_to_cloud_data = cloud_interface_pb2.RobotToCloudData()
            robot_to_cloud_data.ParseFromString(data)
        except Exception:
            _LOGGER.exception("Failed to parse RobotToCloudData")
            return
        self.publish_input_data_cb(robot_to_cloud_data)

    def on_audio_received(self, samples: PcmAudioSamples, opus: npt.NDArray[np.int8]) -> None:  # noqa: ARG002
        self.publish_audio_to_session_cb(samples)

    def on_video_received(self, timestamp_ns: int, data: npt.NDArray[np.int8]) -> None:
        frames = []

        try:
            h264_packets = self.h264_codec.parse(data.tobytes())
        except av.error.InvalidDataError:
            _LOGGER.warning("Failed to parse H.264 video data.")
            h264_packets = []

        for packet in h264_packets:
            try:
                frames.extend(self.h264_codec.decode(packet))
            except av.error.InvalidDataError:
                _LOGGER.exception("Failed to decode H264 video packet")

        if not frames:
            # The reason we emit a warning but continue is that we still want to log the H.264 data even if decoding fails
            _LOGGER.warning("No frames decoded from received video packets")
        if len(frames) > 1:
            _LOGGER.warning("More than one frame decoded from received video packet, only using the latest one")

        image = cast(ImageDataHWC, frames[-1].to_ndarray(format="rgb24")) if frames else None
        self.publish_input_video_cb(timestamp_ns, data.tobytes(), image)


class SrtSession(ThreadedSession):
    """A session specialized for using an  `SrtConnection` as transport."""

    srt_connection: SrtConnection
    has_received_audio: bool = False

    def __init__(
        self,
        session_id: str,
        pipeline_configuration: PipelineConfiguration,
        airtable_client: AirtableClient,
        io_loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        """Constructor.

        Args:
            session_id: The session ID.
            pipeline_configuration: The pipeline configuration to use for this session.
            airtable_client: Airtable client for downstream services.
            repositories: Database-backed repositories for downstream services.
            io_loop: Event loop used by the task system runner.
        """
        super().__init__(
            session_id=session_id,
            pipeline_configuration=pipeline_configuration,
            io_loop=io_loop,
            airtable_client=airtable_client,
        )
        self._last_reported_statistics = SrtStatistics(
            data_packets_sent=0,
            data_packets_received=0,
            data_packets_sent_lost=0,
            data_packets_received_lost=0,
            data_round_trip_time_ms=0.0,
            data_estimated_available_send_bandwidth_kbps=0.0,
            video_packets_sent=0,
            video_packets_received=0,
            video_packets_sent_lost=0,
            video_packets_received_lost=0,
            video_round_trip_time_ms=0.0,
            video_estimated_available_send_bandwidth_kbps=0.0,
        )
        self._metric_attributes = {"session_id": self.session_id}

    def publish_output_audio(self, pcm_16_data: PcmAudioSamples) -> None:
        """Publish audio data generated from the session to the SRT client.

        Args:
            pcm_16_data: The audio data to publish.
        """
        self.srt_connection.send_audio(pcm_16_data)

    def publish_output_data(self, data: cloud_interface_pb2.CloudToRobotData) -> None:
        """Publish data to the robot.

        Args:
            data: Data to send to the robot.
        """
        self.srt_connection.send_data(data.SerializeToString())

    def report_metrics(self) -> None:
        """Report session-specific metrics."""
        if not (statistics := self.srt_connection.get_statistics()):
            _LOGGER.error("Failed to get SRT connection statistics")
            return

        _SRT_STAT_COUNTERS["data_packets_sent"].add(
            statistics.data_packets_sent - self._last_reported_statistics.data_packets_sent,
            self._metric_attributes,
        )
        _SRT_STAT_COUNTERS["data_packets_received"].add(
            statistics.data_packets_received - self._last_reported_statistics.data_packets_received,
            self._metric_attributes,
        )
        _SRT_STAT_COUNTERS["data_packets_sent_lost"].add(
            statistics.data_packets_sent_lost - self._last_reported_statistics.data_packets_sent_lost,
            self._metric_attributes,
        )
        _SRT_STAT_COUNTERS["data_packets_received_lost"].add(
            statistics.data_packets_received_lost - self._last_reported_statistics.data_packets_received_lost,
            self._metric_attributes,
        )
        _SRT_STAT_GAUGES["data_round_trip_time_ms"].set(statistics.data_round_trip_time_ms, self._metric_attributes)
        _SRT_STAT_GAUGES["data_estimated_available_send_bandwidth_kbps"].set(
            statistics.data_estimated_available_send_bandwidth_kbps, self._metric_attributes
        )
        _SRT_STAT_COUNTERS["video_packets_sent"].add(
            statistics.video_packets_sent - self._last_reported_statistics.video_packets_sent,
            self._metric_attributes,
        )
        _SRT_STAT_COUNTERS["video_packets_received"].add(
            statistics.video_packets_received - self._last_reported_statistics.video_packets_received,
            self._metric_attributes,
        )
        _SRT_STAT_COUNTERS["video_packets_sent_lost"].add(
            statistics.video_packets_sent_lost - self._last_reported_statistics.video_packets_sent_lost,
            self._metric_attributes,
        )
        _SRT_STAT_COUNTERS["video_packets_received_lost"].add(
            statistics.video_packets_received_lost - self._last_reported_statistics.video_packets_received_lost,
            self._metric_attributes,
        )
        _SRT_STAT_GAUGES["video_round_trip_time_ms"].set(statistics.video_round_trip_time_ms, self._metric_attributes)
        _SRT_STAT_GAUGES["video_estimated_available_send_bandwidth_kbps"].set(
            statistics.video_estimated_available_send_bandwidth_kbps, self._metric_attributes
        )

        self._last_reported_statistics = statistics


class SrtService(lightberry_srt_server.SrtServerBase[SrtConnection]):
    """SRT connection management server."""

    def __init__(
        self,
        host: str,
        srt_data_port: int,
        srt_video_port: int,
        server: OrchestrationServer,
    ) -> None:
        """Constructors.

        Args:
            host: Host address to bind to.
            srt_data_port: Port number for SRT data connections.
            srt_video_port: Port number for SRT video connections.
            sessions: Dictionary register new sessions with.
            server: The root server managing this SRT service.
        """
        super().__init__(
            host,
            srt_data_port,
            srt_video_port,
            logging.getLogger("lightberry_srt_server"),
            connection_class=SrtConnection,
        )
        self.srt_data_port = srt_data_port
        self.srt_video_port = srt_video_port
        self.server = server
        self._time_since_metrics_flush_ms = 0
        self._background_thread_pool = multiprocessing.pool.ThreadPool(processes=1)

    def on_connection_created(self, connection: SrtConnection) -> None:
        session = self.server.sessions.get(connection.session_id)
        if not session:
            _LOGGER.error("SRT connection created with unknown session ID: %s", connection.session_id)
            return

        # DO NOT REMOVE: ty on macOS can't resolve lightberry_srt_server so it marks this ignore as unused, but CI needs it.
        session.srt_connection = connection  # type: ignore[invalid-assignment]  # SRT callback only fires for SrtSession
        connection.publish_audio_to_session_cb = session.publish_input_audio
        connection.publish_input_data_cb = session.publish_input_data
        connection.publish_input_video_cb = functools.partial(self._publish_video_and_log, session)
        if session.session_logger is not None:
            session.session_logger.event("session", "Robot connected (SRT)")
        asyncio.run_coroutine_threadsafe(
            self.server.set_connection_state(
                device_api_key=session.pipeline_configuration.device_api_key,
                connection_state=ConnectionState.CONNECTED,
                session_logs_url=session.session_logs_url,
            ),
            self.server.loop,
        )

    def _publish_video_and_log(
        self, session: Session, timestamp_ns: int, h264_packet: bytes, image: ImageDataHWC | None
    ) -> None:
        """Publish video data received from the SRT client to the session and log it."""
        if image is not None:
            session.publish_input_video(TimestampedImage(image=image, timestamp_ns=timestamp_ns))
        if session.log_writer is not None:
            session.log_writer.write_input_video(h264_packet, timestamp_ns)

    def on_connection_destroyed(self, connection: SrtConnection) -> None:
        _LOGGER.info("SRT connection destroyed for session %s", connection.session_id)
        session = self.server.sessions.get(connection.session_id)
        if not session:
            _LOGGER.error("SRT connection destroyed with unknown session ID: %s", connection.session_id)
            return

        asyncio.run_coroutine_threadsafe(
            self.server.set_connection_state(
                device_api_key=session.pipeline_configuration.device_api_key,
                connection_state=ConnectionState.NOT_CONNECTED,
            ),
            self.server.loop,
        )
        if session.session_logger is not None:
            session.session_logger.event("session", "Robot disconnected")

        # Move session to lingering state (keeps log viewer accessible)
        self.server.end_session(connection.session_id)

        log_writer = session.log_writer
        session.stop(close_log=True)
        if log_writer is not None:
            self._background_thread_pool.apply_async(upload_session_log, (log_writer, connection.session_id))

    def poll(self, timeout_ms: int) -> int:
        """Poll the SRT server for new events."""
        self._time_since_metrics_flush_ms += timeout_ms
        # Flush metrics every 5 seconds
        if self._time_since_metrics_flush_ms >= 5_000:
            _ACTIVE_SESSIONS.set(len(self.server.sessions))
            for session in self.server.sessions.values():
                if isinstance(session, SrtSession):
                    session.report_metrics()
            self._time_since_metrics_flush_ms = 0
        return super().poll(timeout_ms=timeout_ms)

    def shutdown(self) -> None:
        """Shutdown the SRT server."""
        super().shutdown()
        self._background_thread_pool.close()
        self._background_thread_pool.join()


def _parse_ip_address(address: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Parse an IP address from a string.

    Args:
        address: The IP address to parse.

    Returns:
        The parsed IP address or None if the address is not a valid IP address.
    """
    try:
        return ipaddress.ip_address(address)
    except ValueError:
        return None


def _format_host_for_url(host: str) -> str:
    """Format an IP host for use in a URL."""
    parsed_host = _parse_ip_address(host)
    if isinstance(parsed_host, ipaddress.IPv6Address):
        return f"[{host}]"
    return host


class OrchestrationServer(ServerBase[Session]):
    """Server for orchestration SRT-based agents.

    This server handles session creation and the WebRTC-based debug viewer for SRT connections.
    """

    def __init__(
        self,
        host: str,
        http_port: int,
        srt_data_port: int,
        srt_video_port: int,
        ipv4_addresses: list[str],
        ipv6_addresses: list[str],
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        """Constructor.

        Args:
            host: Host address to bind to
            http_port: Port number to listen on
            srt_data_port: Port number for SRT data connections
            srt_video_port: Port number for SRT video connections
            ipv4_addresses: List of IPv4 addresses of this instance
            ipv6_addresses: List of IPv6 addresses of this instance
            loop: The asyncio event loop to use
        """
        super().__init__(host, http_port, loop)
        setup_auth(self.app, loop)
        self.ipv4_addresses = ipv4_addresses
        self.ipv6_addresses = ipv6_addresses
        self._all_ip_addresses = set(ipv4_addresses + ipv6_addresses)
        self._default_address = "127.0.0.1"
        if ipv4_addresses:
            self._default_address = ipv4_addresses[0]
        elif ipv6_addresses:
            self._default_address = ipv6_addresses[0]

        self.srt_server = SrtService(
            "::",
            srt_data_port,
            srt_video_port,
            self,
        )

        self._streaming_js_path = _UI_DIRECTORY / "streaming.js"
        self._index_html_path = _UI_DIRECTORY / "index.html"
        if not self._streaming_js_path.exists():
            _LOGGER.error("UI file not found: %s", self._streaming_js_path)
        if not self._index_html_path.exists():
            _LOGGER.error("UI file not found: %s", self._index_html_path)

        # Log viewer routes (sessions list, log page, WebSocket, save)
        setup_log_routes(self.app, self)

        self.app.router.add_get("/sessions/{session_id}", self.handle_session_viewer)
        self.app.router.add_get("/streaming.js", self.handle_streaming_js)
        self.app.router.add_post("/create_session", self.handle_create_session)
        self.app.router.add_post("/sessions/{session_id}/answer", self.handle_session_viewer_webrtc_answer)
        self.app.router.add_post("/sessions/{session_id}/webrtc", self.handle_session_viewer_webrtc)
        self.app.router.add_post("/webrtc/offer", self.handle_webrtc_session_offer)
        self.app.router.add_route("OPTIONS", "/webrtc/offer", self.handle_webrtc_cors_preflight)

    def _select_srt_ip(self, request: aiohttp.web.Request) -> str:
        """Select the SRT IP address to return based on the client's routing.

        This function is designed to bypass load balancers and reverse proxies to expose the actual IP address to the
        client.

        If `X-Forwarded-For` is present (e.g. behind a load balancer) we're behind a load balancer or proxy. So we
        return the default address matching the IP version the client is using.

        If `Host` is present we return the IP address the client was using to connect to the server.

        If no other information is available we return the default address matching the IP version the server is
        using.

        Args:
            request: The incoming HTTP request.

        Returns:
            The IP address to use for SRT connections.
        """
        if forwarded_for := request.headers.get("X-Forwarded-For"):
            # X-Forwarded-For may contain a comma-separated list; the first entry is the original client.
            client_ip = forwarded_for.split(",")[0].strip()
        elif (host := request.headers.get("Host")) and _parse_ip_address(host) is not None:
            return host
        elif request.transport:
            client_ip = request.transport.get_extra_info("peername", default="")
            # Since we're not behind a proxy attempt to use the sockname's IP
            if server_ip_and_port := request.transport.get_extra_info("sockname"):
                return server_ip_and_port[0]
        else:
            return self._default_address

        try:
            client_address = ipaddress.ip_address(client_ip)
        except ValueError:
            _LOGGER.warning("Failed to parse client IP address: %s", client_ip)
            return self._default_address

        is_ipv6 = isinstance(client_address, ipaddress.IPv6Address) and not client_address.ipv4_mapped
        if is_ipv6:
            return self.ipv6_addresses[0] if self.ipv6_addresses else self._default_address
        return self.ipv4_addresses[0] if self.ipv4_addresses else self._default_address

    def _build_session_logs_url(self, request: aiohttp.web.Request, session_id: str) -> str:
        """Build the live session WebSocket URL for a session."""
        # The dashboard cannot establish the direct IPv6 websocket route reliably, so prefer
        # the instance's public IPv4 whenever one is available for log streaming links.
        log_host = self.ipv4_addresses[0] if self.ipv4_addresses else self._select_srt_ip(request)
        log_host = _format_host_for_url(log_host)
        return f"ws://{log_host}:{self.http_port}/sessions/{session_id}/logs/ws"

    @_TRACER.start_as_current_span("Create session", kind=trace.SpanKind.SERVER)
    async def handle_create_session(self, request: aiohttp.web.Request) -> aiohttp.web.Response:
        """Handle POST requests to create a session for a device.

        Args:
            request: The incoming HTTP request

        Returns:
            JSON response with device fields or error status
        """
        start_time = asyncio.get_running_loop().time()

        create_session_request = cloud_interface_pb2.CreateSessionRequest()
        try:
            request_json: dict[str, Any] = await request.json()
            # This is to support migration from the old device_id field to api_key
            if device_id := request_json.pop("deviceId", None):
                request_json["apiKey"] = device_id
            json_format.ParseDict(request_json, create_session_request)
        except Exception:
            _LOGGER.exception("Failed to parse CreateSessionRequest")
            return aiohttp.web.json_response({"error": "Invalid create session request"}, status=400)

        pipeline_or_error = await self.create_pipeline(create_session_request)
        if isinstance(pipeline_or_error, aiohttp.web.Response):
            return pipeline_or_error

        session_id = f"sess_{ULID()}"
        session = SrtSession(
            session_id=session_id,
            pipeline_configuration=pipeline_or_error,
            airtable_client=self.airtable_client,
        )
        self.sessions[session_id] = session

        session.session_logger = SessionLogger(session_id, ws_loop=self.loop)

        srt_ip = self._select_srt_ip(request)
        response = cloud_interface_pb2.CreateSessionResponse(
            srt_host=srt_ip,
            session_id=session_id,
            srt_data_port=self.srt_server.srt_data_port,
            data_passphrase=str(uuid.uuid4()),
            srt_video_port=self.srt_server.srt_video_port,
            video_passphrase=str(uuid.uuid4()),
        )

        session.session_logs_url = self._build_session_logs_url(request, session_id)
        self.srt_server.register_session(response.session_id, response.data_passphrase, response.video_passphrase)

        log_file_path = Path(tempfile.gettempdir()) / f"session_{session_id}.mcap"
        log_writer = LogWriter(log_file_path)
        log_writer.start()
        log_writer.write_create_session_request(
            create_session_request, int(datetime.datetime.now(datetime.UTC).timestamp() * 1e9)
        )

        with _TRACER.start_as_current_span("Start session"):
            await session.start(log_writer=log_writer)

        _LOGGER.info(
            "Session %s\n\t%s %s (S/N: %s)\n\tView it at http://%s:%s/sessions/%s\n\tLive logs at http://%s:%s/sessions/%s/logs",
            session_id,
            create_session_request.robot_info.robot_manufacturer or "Unknown Manufacturer",
            create_session_request.robot_info.robot_model or "Unknown Model",
            create_session_request.robot_info.serial_number or "N/A",
            srt_ip,
            self.http_port,
            session_id,
            srt_ip,
            self.http_port,
            session_id,
        )
        _SESSION_START_LATENCY.record(asyncio.get_running_loop().time() - start_time)
        asyncio.create_task(self.check_srt_session_is_connected(session_id, timeout_seconds=10))
        return aiohttp.web.json_response(text=json_format.MessageToJson(response, preserving_proto_field_name=True))

    async def check_srt_session_is_connected(self, session_id: str, timeout_seconds: int) -> None:
        """Check if an SRT session is connected after a given time period.

        If the session is not connected after the timeout, the session is ended.

        Args:
            session_id: The session ID to check.
            timeout_seconds: The time period to check after.
        """
        await asyncio.sleep(timeout_seconds)
        if isinstance(session := self.sessions.get(session_id), SrtSession):
            statistics = session.srt_connection.get_statistics()
            # If the statistics are not available, the session is not connected.
            if statistics is None:
                _LOGGER.info("Session %s not connected after %s seconds", session_id, timeout_seconds)
                session.stop()
                self.end_session(session_id)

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

    @_TRACER.start_as_current_span("Create WebRTC session", kind=trace.SpanKind.SERVER)
    async def handle_webrtc_session_offer(self, request: aiohttp.web.Request) -> aiohttp.web.Response:
        """Handle WebRTC offer requests for robot sessions from the dashboard.

        Args:
            request: The incoming HTTP request containing the SDP offer.

        Returns:
            JSON response with SDP answer or error status.
        """
        try:
            offer_payload = await request.json()
        except aiohttp.ContentTypeError, json.JSONDecodeError:
            return aiohttp.web.json_response({"error": "Invalid JSON"}, status=400, headers=cors_headers(request))

        if offer_payload.get("type") != "offer" or "sdp" not in offer_payload:
            return aiohttp.web.json_response({"error": "Invalid offer"}, status=400, headers=cors_headers(request))

        create_session_request = cloud_interface_pb2.CreateSessionRequest()
        try:
            if not (create_session_request_dict := offer_payload.get("createSessionRequest")):
                return aiohttp.web.json_response(
                    {"error": "Missing create session request"}, status=400, headers=cors_headers(request)
                )
            json_format.ParseDict(create_session_request_dict, create_session_request)
        except json_format.ParseError, TypeError, ValueError:
            return aiohttp.web.json_response(
                {"error": "Invalid create session request"}, status=400, headers=cors_headers(request)
            )

        pipeline_or_error = await self.create_pipeline(
            create_session_request, update_device_info=True, cors_headers=cors_headers(request)
        )
        if isinstance(pipeline_or_error, aiohttp.web.Response):
            return pipeline_or_error

        session_description = RTCSessionDescription(
            sdp=offer_payload["sdp"],
            type=offer_payload["type"],
        )
        peer_connection = RTCPeerConnection(
            RTCConfiguration(iceServers=[RTCIceServer(urls=["stun:stun.l.google.com:19302"])])
        )

        session_id = f"sess_{ULID()}"
        session = WebRtcSession(
            session_id=session_id,
            pipeline_configuration=pipeline_or_error,
            peer_connection=peer_connection,
            airtable_client=self.airtable_client,
        )
        session.session_logger = SessionLogger(session_id, ws_loop=self.loop)
        session.session_logs_url = self._build_session_logs_url(request, session_id)
        self.sessions[session_id] = session
        _LOGGER.info("WebRTC session created: %s — live logs at /sessions/%s/logs", session_id, session_id)

        @peer_connection.on("connectionstatechange")
        async def on_connection_state_change() -> None:
            _LOGGER.debug(
                "WebRTC peer is %s",
                peer_connection.connectionState,
            )
            match peer_connection.connectionState:
                case "connected":
                    if session.session_logger is not None:
                        session.session_logger.event("session", "Robot connected (WebRTC)")
                    await session.start()
                case "failed" | "closed" | "disconnected":
                    if session.session_logger is not None:
                        session.session_logger.event("session", "Robot disconnected (WebRTC)")
                    self.end_session(session_id)
                    session.stop()

        await peer_connection.setRemoteDescription(session_description)
        answer = await peer_connection.createAnswer()
        await peer_connection.setLocalDescription(answer)

        return aiohttp.web.json_response(
            {
                "sdp": peer_connection.localDescription.sdp,
                "type": peer_connection.localDescription.type,
                "session_id": session_id,
                "log_url": session.session_logs_url,
            },
            headers=cors_headers(request),
        )

    async def handle_streaming_js(self, _request: aiohttp.web.Request) -> aiohttp.web.StreamResponse:
        """Serve the streaming.js file.

        Args:
            request: The incoming HTTP request

        Returns:
            JavaScript file contents or 404 error
        """
        return aiohttp.web.FileResponse(self._streaming_js_path)

    async def handle_session_viewer(self, request: aiohttp.web.Request) -> aiohttp.web.StreamResponse:
        """Serve the WebRTC viewer HTML page for a session.

        Args:
            request: The incoming HTTP request

        Returns:
            HTML page or 404 error
        """
        session_id = request.match_info["session_id"]
        if session_id not in self.sessions:
            return aiohttp.web.json_response({"error": "Session not found"}, status=404)

        return aiohttp.web.FileResponse(self._index_html_path)

    async def handle_session_viewer_webrtc(self, request: aiohttp.web.Request) -> aiohttp.web.Response:
        """Handle WebRTC connection requests.

        Receives an SDP offer from the client and returns an SDP answer. Note that WebRTC is only used for the debug
        viewer. The actual robot data is transmitted over SRT.

        Args:
            request: The incoming HTTP request containing the SDP offer

        Returns:
            JSON response with SDP answer or error status
        """
        session_id = request.match_info["session_id"]
        if session_id not in self.sessions:
            return aiohttp.web.json_response({"error": "Session not found"}, status=404)

        if offer := self.srt_server.create_webrtc_offer(session_id):
            return aiohttp.web.json_response({"type": "offer", "sdp": offer})
        return aiohttp.web.json_response({"error": "Failed to create WebRTC connection"}, status=500)

    async def handle_session_viewer_webrtc_answer(self, request: aiohttp.web.Request) -> aiohttp.web.Response:
        """Handle WebRTC answers.

        Args:
            request: The incoming HTTP request containing the SDP answer

        Returns:
            JSON response with SDP answer or error status
        """
        session_id = request.match_info["session_id"]
        if session_id not in self.sessions:
            return aiohttp.web.json_response({"error": "Session not found"}, status=404)

        try:
            answer = await request.json()
        except aiohttp.ContentTypeError, json.JSONDecodeError:
            return aiohttp.web.json_response({"error": "Invalid JSON"}, status=400)

        if answer.get("type") != "answer" or "sdp" not in answer:
            return aiohttp.web.json_response({"error": "Invalid answer"}, status=400)

        if self.srt_server.handle_webrtc_answer(session_id, answer["sdp"]):
            return aiohttp.web.json_response({})
        return aiohttp.web.json_response({"error": "Failed to create WebRTC connection"}, status=500)

    def start(self) -> None:
        """Start the server and the SRT backend."""
        self._srt_shutdown_event = threading.Event()
        self._srt_thread = threading.Thread(
            target=lightberry_srt_server.run_srt_server_thread,
            args=(self.srt_server, self._srt_shutdown_event),
            daemon=True,
        )
        self._srt_thread.start()
        _LOGGER.info(
            "Started SRT server on data port %s and video port %s",
            self.srt_server.srt_data_port,
            self.srt_server.srt_video_port,
        )
        super().start()

    def stop(self) -> None:
        """Stop the server and the SRT backend."""
        _LOGGER.info("Stopping SRT server...")
        self._srt_shutdown_event.set()
        self._srt_thread.join()
        super().stop()
        _LOGGER.info("SRT server stopped.")


def main() -> None:
    """Main entrypoint for the SRT server."""
    parser = argparse.ArgumentParser(description="SRT session orchestrator")
    parser.add_argument("--host", type=str, default="::", help="Host address to bind to (default: ::)")
    parser.add_argument("--http-port", type=int, default=80, help="HTTP port number to listen on (default: 80)")
    parser.add_argument(
        "--srt-data-port", type=int, default=9000, help="SRT data port number to listen on (default: 9000)"
    )
    parser.add_argument(
        "--srt-video-port", type=int, default=9001, help="SRT video port number to listen on (default: 9001)"
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output.")
    args = parser.parse_args()

    setup_debug_logging(verbose=args.verbose)

    load_dotenv()
    set_up_opentelemetry_exporter()

    event_loop = asyncio.new_event_loop()
    ipv4_addresses = []
    if is_gcp_environment():
        ipv4_addresses = event_loop.run_until_complete(get_gcp_external_ipv4s())

    server = OrchestrationServer(
        host=args.host,
        http_port=args.http_port,
        srt_data_port=args.srt_data_port,
        srt_video_port=args.srt_video_port,
        ipv4_addresses=ipv4_addresses,
        ipv6_addresses=get_ipv6_addresses(),
        loop=event_loop,
    )
    with contextlib.suppress(KeyboardInterrupt):
        server.start()


if __name__ == "__main__":
    main()
