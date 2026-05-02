"""Entrypoint for the WebRTC-based session server implementation."""

import asyncio
import logging
import time
from fractions import Fraction
from typing import TYPE_CHECKING, Final

import av
import numpy as np
from aiortc import (
    MediaStreamTrack,
    RTCDataChannel,
    RTCPeerConnection,
)
from google.protobuf import json_format
from google.protobuf.message import DecodeError

from brains_server.brains.message_types import TimestampedImage
from brains_server.brains.pipeline_configuration import PipelineConfiguration
from brains_server.server.session import ThreadedSession
from brains_server.utils.data_types import PcmAudioSamples
from lightberry.v1 import cloud_interface_pb2

if TYPE_CHECKING:
    from brains_server.external_services.airtable import AirtableClient

_LOGGER = logging.getLogger(__name__)

_AUDIO_OUTPUT_QUEUE_LIMIT_MS: Final = 500


class WebRtcOutputTrack(MediaStreamTrack):
    """Audio track that streams session output audio over WebRTC."""

    kind = "audio"

    def __init__(self, sample_rate_hz: int, frame_duration_ms: int = 10) -> None:
        """Initialize the audio output track.

        Args:
            sample_rate_hz: The sample rate used for audio output.
            frame_duration_ms: The duration of audio frames in milliseconds.
        """
        super().__init__()
        self._sample_rate_hz = sample_rate_hz
        self._frame_samples = int(sample_rate_hz * frame_duration_ms / 1_000)
        self._frame_duration_s = self._frame_samples / sample_rate_hz
        self._time_base = Fraction(1, sample_rate_hz)
        self._next_pts = 0
        self._pending_samples = np.array([], dtype=np.int16)
        self._silence_samples = np.zeros(self._frame_samples, dtype=np.int16)
        self._audio_queue: asyncio.Queue[np.ndarray] = asyncio.Queue(
            maxsize=_AUDIO_OUTPUT_QUEUE_LIMIT_MS // frame_duration_ms
        )

    def enqueue_audio_samples(self, pcm_16_data: PcmAudioSamples) -> None:
        """Queue PCM audio samples to send to the WebRTC peer.

        Args:
            pcm_16_data: The PCM audio samples to send.
        """
        if pcm_16_data.ndim == 2:
            pcm_16_data = pcm_16_data[0]
        if self._audio_queue.full():
            _LOGGER.warning("Audio output queue is full; dropping oldest audio samples.")
        self._audio_queue.put_nowait(pcm_16_data.copy())

    def _build_audio_frame(self, frame_samples: np.ndarray) -> av.AudioFrame:
        """Build an audio frame from mono PCM samples."""
        frame = av.AudioFrame.from_ndarray(frame_samples.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = self._sample_rate_hz
        frame.time_base = self._time_base
        frame.pts = self._next_pts
        self._next_pts += frame.samples
        return frame

    async def recv(self) -> av.AudioFrame:
        """Return the next audio frame for transmission.

        Returns:
            The next audio frame.
        """
        while self._pending_samples.size < self._frame_samples:
            try:
                if self._pending_samples.size == 0:
                    audio_samples = await asyncio.wait_for(
                        self._audio_queue.get(), timeout=self._frame_duration_s * 100
                    )
                else:
                    audio_samples = self._audio_queue.get_nowait()
            except TimeoutError:
                return self._build_audio_frame(self._silence_samples)
            except asyncio.QueueEmpty:
                # Send whatever we have even if it's a partial frame
                break

            if audio_samples.ndim == 2:
                audio_samples = audio_samples[0]
            if audio_samples.size == 0:
                _LOGGER.warning("Received empty audio samples for WebRTC output track.")
                continue
            self._pending_samples = np.concatenate([self._pending_samples, audio_samples])

        if self._pending_samples.size == 0:
            return self._build_audio_frame(self._silence_samples)

        if self._pending_samples.size < self._frame_samples:
            missing_samples = self._frame_samples - self._pending_samples.size
            frame_samples = np.pad(self._pending_samples, (0, missing_samples), mode="constant")
            self._pending_samples = np.array([], dtype=np.int16)
            return self._build_audio_frame(frame_samples)

        frame_samples = self._pending_samples[: self._frame_samples]
        self._pending_samples = self._pending_samples[self._frame_samples :]
        return self._build_audio_frame(frame_samples)


class WebRtcSession(ThreadedSession):
    """A session for WebRTC input and output."""

    def __init__(
        self,
        session_id: str,
        pipeline_configuration: PipelineConfiguration,
        peer_connection: RTCPeerConnection,
        airtable_client: AirtableClient,
    ) -> None:
        """Constructor.

        Args:
            session_id: The session ID.
            pipeline_configuration: The pipeline configuration to use.
            peer_connection: The WebRTC peer connection for media transport.
            airtable_client: Airtable client for downstream services.
        """
        self.media_loop = asyncio.new_event_loop()
        super().__init__(
            session_id=session_id,
            pipeline_configuration=pipeline_configuration,
            io_loop=self.media_loop,
            airtable_client=airtable_client,
        )
        self.peer_connection = peer_connection
        self.audio_output_track: WebRtcOutputTrack = WebRtcOutputTrack(self.sample_rate_hz)
        #: Background tasks for media track processing.
        self.media_tasks: set[asyncio.Task[None]] = set()

        peer_connection.addTrack(self.audio_output_track)
        peer_connection.on("track", self._handle_track)
        peer_connection.on("datachannel", self._handle_data_channel)

    def _handle_track(self, track: MediaStreamTrack) -> None:
        """Handle an incoming media track from the peer.

        Args:
            track: The media track received from the peer.
        """
        match track.kind:
            case "audio":
                task = self.media_loop.create_task(self._consume_audio_track(track))
            case "video":
                task = self.media_loop.create_task(self._consume_video_track(track))
            case _:
                _LOGGER.warning("Unsupported track kind: %s", track.kind)
                return
        self.media_tasks.add(task)
        task.add_done_callback(self.media_tasks.discard)

    async def _consume_audio_track(self, track: MediaStreamTrack) -> None:
        """Consume audio frames from the WebRTC peer.

        Args:
            track: The audio track to consume.
        """
        await self.session_started_event.wait()
        resampler = av.AudioResampler(
            format="s16", layout="mono", rate=self.sample_rate_hz, frame_size=self.sample_rate_hz // 100
        )
        try:
            while True:
                frame = await track.recv()
                for resampled_frame in resampler.resample(frame):  # type: ignore[invalid-argument-type]
                    samples = resampled_frame.to_ndarray()
                    if samples.ndim == 2:
                        samples = samples[0]
                    await self.system_runner.publish_system_input("audio_input", samples.astype(np.int16, copy=False))

        except Exception as error:  # noqa: BLE001
            _LOGGER.info("Audio track ended for session %s: %s", self.session_id, error)

    async def _consume_video_track(self, track: MediaStreamTrack) -> None:
        """Consume video frames from the WebRTC peer.

        Args:
            track: The video track to consume.
        """
        await self.session_started_event.wait()
        try:
            while True:
                frame = await track.recv()
                image = frame.to_ndarray(format="rgb24")  # type: ignore[unresolved-attribute]
                await self.publish_input_video_traced(
                    TimestampedImage(
                        image=image,
                        timestamp_ns=time.time_ns(),
                    )
                )
        except Exception as error:  # noqa: BLE001
            _LOGGER.info("Video track ended for session %s: %s", self.session_id, error)

    def _handle_data_channel(self, channel: RTCDataChannel) -> None:
        """Handle an incoming data channel from the peer.

        Args:
            channel: The data channel received from the peer.
        """
        if channel.label != "data":
            _LOGGER.warning("Ignoring unsupported data channel label: %s", channel.label)
            return
        self.data_channel = channel
        channel.on("message", self._handle_data_channel_message)

    def _handle_data_channel_message(self, message: object) -> None:
        """Handle incoming data channel messages.

        Args:
            message: The message received from the peer.
        """
        if not isinstance(message, (bytes, bytearray)):
            _LOGGER.warning("Ignoring non-binary data channel message: %s", type(message))
            return

        try:
            robot_data = cloud_interface_pb2.RobotToCloudData()
            robot_data.ParseFromString(bytes(message))
        except DecodeError as error:
            _LOGGER.warning("Failed to parse data channel payload: %s", error)
            return

        self.publish_input_data(robot_data)

    def publish_output_audio(self, pcm_16_data: PcmAudioSamples) -> None:
        """Publish output audio to the WebRTC peer.

        Args:
            pcm_16_data: The audio data to publish.
        """
        self.media_loop.call_soon_threadsafe(self.audio_output_track.enqueue_audio_samples, pcm_16_data)

    def publish_output_data(self, data: cloud_interface_pb2.CloudToRobotData) -> None:
        """Publish data to the WebRTC peer.

        Args:
            data: Data to send to the peer.
        """
        self.data_channel.send(json_format.MessageToJson(data, preserving_proto_field_name=True))

    def stop(self, close_log: bool = True) -> None:
        """Stop the WebRTC session."""
        for task in self.media_tasks:
            task.cancel()
        asyncio.create_task(self.peer_connection.close())
        super().stop(close_log=close_log)
