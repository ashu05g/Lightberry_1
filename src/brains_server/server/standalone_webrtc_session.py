"""Entrypoint for a single-session WebRTC-based server."""

import asyncio
import json
import logging
import threading
from pathlib import Path
from typing import Final

import numpy as np
from google.protobuf import json_format, message

import lightberry_webrtc_bindings
from brains_server.brains.message_types import TimestampedImage
from brains_server.brains.pipeline_configuration import PipelineConfiguration
from brains_server.external_services.airtable import AirtableClient
from brains_server.external_services.open_telemetry import get_tracer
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

#: Sample rate used for audio sent to and received from the WebRTC peer.
_AUDIO_SAMPLE_RATE_HZ: Final = 48_000

#: Default ICE servers used to negotiate the WebRTC connection.
_DEFAULT_ICE_SERVERS: Final = [(["stun:stun.l.google.com:19302"], None, None)]

#: Connection states from the bindings that terminate the session.
_TERMINAL_CONNECTION_STATES: Final = frozenset({"failed", "closed", "disconnected"})


class WebRtcSession(Session):
    """A session specialized for using WebRTC as transport."""

    def __init__(
        self,
        session_id: str,
        pipeline_configuration: PipelineConfiguration,
        airtable_client: AirtableClient,
        answer_session: lightberry_webrtc_bindings.WebRtcAnswererSession,
        io_loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        """Constructor.

        Args:
            session_id: The session ID.
            pipeline_configuration: The pipeline configuration to use for this session.
            airtable_client: Airtable client for downstream services.
            answer_session: The WebRTC answerer that owns the peer connection.
            io_loop: Event loop used by the task system runner.
        """
        super().__init__(
            session_id=session_id,
            pipeline_configuration=pipeline_configuration,
            io_loop=io_loop,
            airtable_client=airtable_client,
            sample_rate_hz=_AUDIO_SAMPLE_RATE_HZ,
        )
        self.answer_session = answer_session

    def publish_output_audio(self, pcm_16_data: PcmAudioSamples) -> None:
        """Publish audio data generated from the session to the WebRTC peer.

        Args:
            pcm_16_data: The audio data to publish.
        """
        self.answer_session.send_pcm_audio_data(bytes(pcm_16_data))

    def publish_output_data(self, data: cloud_interface_pb2.CloudToRobotData) -> None:
        """Publish data to the robot as Protobuf-JSON UTF-8 bytes.

        Args:
            data: Data to send to the robot.
        """
        payload = json_format.MessageToJson(data, preserving_proto_field_name=True).encode("utf-8")
        self.answer_session.send_data(payload)


def feed_session(
    answer_session: lightberry_webrtc_bindings.WebRtcAnswererSession,
    session: WebRtcSession,
) -> None:
    """Poll the WebRTC answerer for messages and feed the session with them."""
    try:
        while True:
            match answer_session.poll():
                case lightberry_webrtc_bindings.AudioMessage(pcm16_data=pcm16_data):
                    session.publish_input_audio(pcm_16_data=np.frombuffer(pcm16_data, dtype=np.int16))
                case lightberry_webrtc_bindings.DataMessage(data=data):
                    robot_to_cloud_data = cloud_interface_pb2.RobotToCloudData()
                    try:
                        robot_to_cloud_data.ParseFromString(bytes(data))
                    except message.DecodeError:
                        _LOGGER.exception("Failed to parse RobotToCloudData")
                        continue
                    session.publish_input_data(robot_to_cloud_data)
                case lightberry_webrtc_bindings.VideoMessage(
                    rgb_decoded_image=rgb_decoded_image,
                    image_shape=image_shape,
                    timestamp_ns=timestamp_ns,
                ) if rgb_decoded_image is not None and image_shape is not None:
                    session.publish_input_video(
                        TimestampedImage(
                            image=np.frombuffer(rgb_decoded_image, dtype=np.uint8).reshape(image_shape),
                            timestamp_ns=timestamp_ns,
                        ),
                    )
                case lightberry_webrtc_bindings.VideoMessage() as video_message:
                    _LOGGER.warning(
                        "Received invalid video message, rgb_decoded_image=%s, image_shape=%s, timestamp_ns=%s",
                        video_message.rgb_decoded_image is not None,
                        video_message.image_shape,
                        video_message.timestamp_ns,
                    )
                case lightberry_webrtc_bindings.ConnectionStateMessage(state=state):
                    _LOGGER.debug("Connection state: %s", state)
                    if state in _TERMINAL_CONNECTION_STATES:
                        session.stop()
                        break
                case None:  # Channel closed.
                    session.stop()
                    break
                case x:
                    _LOGGER.warning("Received unknown message: %s", x)
    except Exception:
        _LOGGER.exception("Error in feed_session")


def _parse_request_file(request_file: Path) -> tuple[cloud_interface_pb2.CreateSessionRequest, str]:
    """Parse the standalone WebRTC request file.

    The request file contains a JSON object with two top-level keys:

    - `create_session_request`: a JSON-serialized `lightberry.v1.CreateSessionRequest`.
    - `offer_sdp`: the SDP offer string from the WebRTC client.
    """
    with request_file.open() as handle:
        body = json.load(handle)
    if not isinstance(body, dict):
        raise TypeError("Request file must contain a JSON object")
    create_session_request_dict = body.get("create_session_request")
    offer_sdp = body.get("offer_sdp")
    if not isinstance(create_session_request_dict, dict):
        raise TypeError("Request file is missing 'create_session_request' object")
    if not isinstance(offer_sdp, str):
        raise TypeError("Request file is missing 'offer_sdp' string")
    if not offer_sdp:
        raise ValueError("Request file 'offer_sdp' must be non-empty")

    create_session_request = cloud_interface_pb2.CreateSessionRequest()
    json_format.ParseDict(create_session_request_dict, create_session_request)
    return create_session_request, offer_sdp


def _write_response_file(response_file: Path, session_id: str, answer_sdp: str) -> None:
    """Serialize the create-session response and SDP answer to the host's response file."""
    session_response = cloud_interface_pb2.CreateSessionResponse()
    session_response.session_id = session_id
    response_file.write_text(
        json.dumps(
            {
                "create_session_response": json.loads(
                    json_format.MessageToJson(session_response, preserving_proto_field_name=True),
                ),
                "sdp": answer_sdp,
            },
        ),
    )


async def _async_main(args: Arguments) -> None:
    """Main async entrypoint for the WebRTC standalone server."""
    create_session_request, offer_sdp = _parse_request_file(args.request_file)

    async with prepare_session_setup(
        create_session_request,
        tracer=_TRACER,
        span_name="standalone_webrtc_session.pipeline_startup",
    ) as pipeline:
        answer_session = lightberry_webrtc_bindings.WebRtcAnswererSession(
            output_audio_sample_rate_hz=_AUDIO_SAMPLE_RATE_HZ,
            ice_servers=_DEFAULT_ICE_SERVERS,
        )
        session = WebRtcSession(
            airtable_client=await AirtableClient.from_environment(),
            session_id=args.session_id.strip(),
            pipeline_configuration=pipeline,
            answer_session=answer_session,
        )

        with _TRACER.start_as_current_span("standalone_webrtc_session.accept_offer"):
            answer_sdp = await asyncio.to_thread(answer_session.accept_offer, offer_sdp)

        _write_response_file(args.response_file, args.session_id.strip(), answer_sdp)

    thread = threading.Thread(
        target=feed_session,
        args=(answer_session, session),
        name="webrtc-poll",
    )
    await session.start()
    thread.start()
    try:
        await session.session_stopped_event.wait()
    finally:
        try:
            answer_session.close()
        except Exception:
            _LOGGER.exception("Failed to close WebRTC answerer session")
        thread.join(timeout=5.0)


def main() -> None:
    """Main entrypoint for the standalone WebRTC session."""
    parse_arguments_and_run(_async_main)


if __name__ == "__main__":
    main()
