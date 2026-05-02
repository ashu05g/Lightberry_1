"""Entrypoint for a single session Secure Reliable Transport (SRT)-based server.

This entrypoint works by taking in a session creation request and writing out a response file.
The written response file can then be used to connect to the session.
"""

import asyncio
import json
import logging
import threading
import uuid
from typing import Final

import numpy as np
from google.protobuf import json_format, message
from opentelemetry import metrics

import lightberry_srt_server_bindings
from brains_server.brains.message_types import TimestampedImage
from brains_server.brains.pipeline_configuration import PipelineConfiguration
from brains_server.external_services.airtable import AirtableClient
from brains_server.external_services.open_telemetry import get_meter, get_tracer
from brains_server.server.session import Session
from brains_server.server.standalone_process import (
    Arguments,
    parse_arguments_and_run,
    prepare_session_setup,
)
from brains_server.utils.data_types import PcmAudioSamples
from lightberry.v1 import cloud_interface_pb2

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


class SrtSession(Session):
    """A session specialized for using SRT as transport."""

    has_received_audio: bool = False

    def __init__(
        self,
        session_id: str,
        pipeline_configuration: PipelineConfiguration,
        airtable_client: AirtableClient,
        srt_server: lightberry_srt_server_bindings.SrtServer,
        io_loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        """Constructor.

        Args:
            session_id: The session ID.
            pipeline_configuration: The pipeline configuration to use for this session.
            airtable_client: Airtable client for downstream services.
            repositories: Database-backed repositories for downstream services.
            srt_server: The SRT server to use for this session.
            io_loop: Event loop used by the task system runner.
        """
        super().__init__(
            session_id=session_id,
            pipeline_configuration=pipeline_configuration,
            io_loop=io_loop,
            airtable_client=airtable_client,
        )
        self.srt_server = srt_server
        self._metric_attributes = {}
        self._last_reported_statistics: lightberry_srt_server_bindings.SrtServerStatistics = (
            lightberry_srt_server_bindings.SrtServerStatistics()
        )

    def publish_output_audio(self, pcm_16_data: PcmAudioSamples) -> None:
        """Publish audio data generated from the session to the SRT client.

        Args:
            pcm_16_data: The audio data to publish.
        """
        self.srt_server.send_pcm_audio_data(bytes(pcm_16_data))

    def publish_output_data(self, data: cloud_interface_pb2.CloudToRobotData) -> None:
        """Publish data to the robot.

        Args:
            data: Data to send to the robot.
        """
        self.srt_server.send_data(data.SerializeToString())

    def report_metrics(self) -> None:
        """Report session-specific metrics."""
        statistics: lightberry_srt_server_bindings.SrtServerStatistics | None = self.srt_server.get_statistics()
        if not statistics:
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


def feed_session(srt_server: lightberry_srt_server_bindings.SrtServer, session: SrtSession) -> None:
    """Poll the SRT server for data and feed the session with it."""
    while True:
        match srt_server.poll():
            case lightberry_srt_server_bindings.AudioMessage(pcm16_data=pcm16_data):
                session.publish_input_audio(pcm_16_data=np.frombuffer(pcm16_data, dtype=np.int16))
            case lightberry_srt_server_bindings.DataMessage(data=data):
                cloud_to_robot_data = cloud_interface_pb2.RobotToCloudData()
                try:
                    cloud_to_robot_data.ParseFromString(data)
                except message.DecodeError:
                    _LOGGER.exception("Failed to parse RobotToCloudData")
                    return
                session.publish_input_data(cloud_to_robot_data)
            case lightberry_srt_server_bindings.VideoMessage() as video_message:
                # TODO log H.264 data
                if video_message.timestamp_ns is None:
                    _LOGGER.warning("Received video message with no timestamp")
                    return
                if video_message.rgb_decoded_image is None:
                    _LOGGER.warning("Received video message that could not be decoded")
                    return
                session.publish_input_video(
                    TimestampedImage(
                        image=np.frombuffer(video_message.rgb_decoded_image, dtype=np.uint8).reshape(
                            video_message.image_shape
                        ),
                        timestamp_ns=video_message.timestamp_ns,
                    ),
                )
            case None:  # Client disconnected
                session.stop()
                break
            case x:
                _LOGGER.warning("Received unknown message: %s", x)


async def _async_main(args: Arguments) -> None:
    """Main async entrypoint for the SRT server."""
    with args.request_file.open() as request_file:
        request_json = json.load(request_file)
        create_session_request = cloud_interface_pb2.CreateSessionRequest()
        json_format.ParseDict(request_json, create_session_request)

    async with prepare_session_setup(
        create_session_request,
        tracer=_TRACER,
        span_name="standalone_srt_session.pipeline_startup",
    ) as pipeline:
        passphrase = uuid.uuid4().hex
        srt_server = lightberry_srt_server_bindings.SrtServer(passphrase=passphrase)
        session = SrtSession(
            airtable_client=await AirtableClient.from_environment(),
            session_id=args.session_id.strip(),
            pipeline_configuration=pipeline,
            srt_server=srt_server,
        )

        session_response = cloud_interface_pb2.CreateSessionResponse()
        session_response.video_passphrase = passphrase
        session_response.srt_video_port = srt_server.video_port
        session_response.srt_data_port = srt_server.data_port
        session_response.srt_host = ""
        session_response.session_id = args.session_id.strip()
        session_response.data_passphrase = passphrase

        args.response_file.write_text(json_format.MessageToJson(session_response, preserving_proto_field_name=True))

    thread = threading.Thread(
        target=feed_session,
        args=(srt_server, session),
        name="srt-data-queue-poller",
    )
    await session.start()
    thread.start()
    await session.session_stopped_event.wait()
    thread.join(timeout=5.0)


def main() -> None:
    """Main entrypoint for the SRT server."""
    parse_arguments_and_run(_async_main)


if __name__ == "__main__":
    main()
