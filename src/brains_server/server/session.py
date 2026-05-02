import abc
import asyncio
import base64
import contextlib
import io
import threading
from collections.abc import Coroutine
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Final

import PIL.Image
from opentelemetry import trace

from brains_server.agents.thinking_agent import create_thinking_agent
from brains_server.brains.message_types import TimestampedImage
from brains_server.brains.pipeline_configuration import PipelineConfiguration
from brains_server.external_services.airtable import AirtableClient
from brains_server.external_services.open_telemetry import get_tracer
from brains_server.logging.log_writer import LogWriter
from brains_server.sound_effects import Sound, get_sound_frames
from brains_server.utils.data_types import PcmAudioSamples
from lightberry.v1 import cloud_interface_pb2

if TYPE_CHECKING:
    from brains_server.logging.session_logger import SessionLogger

_TRACER = get_tracer()

#: Boot-up sound frames to play when a new SRT connection is established.
_BOOT_UP_SOUND_FRAMES: Final = get_sound_frames(Sound.BOOT_UP)


class Session(abc.ABC):
    """A session for a robot.

    A session represents the entire cloud side of a robot.
    """

    def __init__(
        self,
        session_id: str,
        pipeline_configuration: PipelineConfiguration,
        airtable_client: AirtableClient,
        sample_rate_hz: int = 48_000,
        io_loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        """Constructor.

        Args:
            session_id: The unique ID of the session.
            pipeline_configuration: The pipeline configuration to use.
            airtable_client: Airtable client for downstream services.
            repositories: Database-backed repositories for downstream services.
            sample_rate_hz: The sample rate of the input and output audio.
            io_loop: Event loop used by the task system runner.
        """
        #: The unique ID of the session.
        self.session_id = session_id
        #: The timestamp when the session was created.
        self.created_at = datetime.now(UTC)
        #: The sample rate of the input and output audio.
        self.sample_rate_hz = sample_rate_hz
        #: The log writer for the session.
        self.log_writer: LogWriter | None = None
        #: The session logger for live log streaming.
        self.session_logger: SessionLogger | None = None
        #: The pipeline configuration to use.
        self.pipeline_configuration = pipeline_configuration
        #: Event loop used by the task system runner.
        self.io_loop: asyncio.AbstractEventLoop | None = io_loop
        #: Whether the session is running.
        self.is_running = False
        #: Airtable client for downstream services (e.g. face registration).
        self.airtable_client = airtable_client
        #: Whether the session has received its first audio input.
        self.received_first_audio = False
        #: URL for the session's live log viewer.
        self.session_logs_url: str | None = None
        #: Event to signal session start.
        self.session_started_event = asyncio.Event()
        #: Event to signal session stop.
        self.session_stopped_event = asyncio.Event()

    async def start(self, log_writer: LogWriter | None = None) -> None:
        """Start the session.

        Args:
            log_writer: Optional log writer for session recording.
        """
        if log_writer is not None:
            self.log_writer = log_writer
            log_writer.start()

        self.io_loop = self.io_loop or asyncio.get_running_loop()
        with _TRACER.start_as_current_span("Create thinking agent"):
            self.system_runner = await create_thinking_agent(
                self.pipeline_configuration,
                session_id=self.session_id,
                on_audio_output=self._publish_output_audio_internal,
                on_message_to_robot=self._publish_output_data_internal,
                sample_rate_hz=self.sample_rate_hz,
                io_loop=self.io_loop,
                session_logger=self.session_logger,
                airtable_client=self.airtable_client,
            )
        await self._start_system_runner()
        self.is_running = True
        self.session_started_event.set()
        self.session_stopped_event.clear()

    def stop(self, close_log: bool = True) -> None:
        """Stop the session.

        Args:
            close_log: Whether to close the log writer.
        """
        if not self.is_running:
            return
        if self.log_writer:
            if close_log:
                self.log_writer.finish()
            self.log_writer = None
        self._stop_system_runner()
        self.is_running = False
        self.session_started_event.clear()
        self.session_stopped_event.set()

    async def _start_system_runner(self) -> None:
        """Start the underlying task-system runner."""
        await self.system_runner.start()

    def _stop_system_runner(self) -> None:
        """Stop the underlying task-system runner."""

        async def stop_system_runner() -> None:
            with contextlib.suppress(RuntimeError):
                await self.system_runner.stop()

        self._schedule_on_system_loop(stop_system_runner())

    def _schedule_on_system_loop(self, coroutine: Coroutine[object, object, object]) -> None:
        """Schedule a coroutine on the system runner loop."""
        running_loop: asyncio.AbstractEventLoop | None
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is self.system_runner.io_loop:
            self.system_runner.io_loop.create_task(coroutine)
            return

        def submit_coroutine() -> None:
            self.system_runner.io_loop.create_task(coroutine)

        try:
            self.system_runner.io_loop.call_soon_threadsafe(submit_coroutine)
        except RuntimeError:
            coroutine.close()

    @abc.abstractmethod
    def publish_output_audio(self, pcm_16_data: PcmAudioSamples) -> None:
        """Publish audio data generated from the session.

        Args:
            pcm_16_data: The audio data to publish.
        """

    def _publish_output_audio_internal(self, pcm_16_data: PcmAudioSamples) -> None:
        """Internal method to publish audio data generated from the session.

        Args:
            pcm_16_data: The audio data to publish.
        """
        if self.log_writer:
            self.log_writer.write_output_audio(pcm_16_data, int(datetime.now(UTC).timestamp() * 1e9))
        self.publish_output_audio(pcm_16_data)

    @abc.abstractmethod
    def publish_output_data(self, data: cloud_interface_pb2.CloudToRobotData) -> None:
        """Publish data (like tool calls) to the robot.

        Args:
            data: Data to send to the robot.
        """

    def _publish_output_data_internal(self, data: cloud_interface_pb2.CloudToRobotData) -> None:
        """Internal method to publish data generated from the session.

        Args:
            data: The data to publish.
        """
        if self.log_writer:
            self.log_writer.write_output_data(data, int(datetime.now(UTC).timestamp() * 1e9))
        self.publish_output_data(data)

    async def play_boot_sound(self) -> None:
        """Play the boot-up sound effect."""
        for frame in _BOOT_UP_SOUND_FRAMES:
            self.publish_output_audio(frame)
            await asyncio.sleep(0.0075)

    def publish_input_audio(self, pcm_16_data: PcmAudioSamples) -> None:
        """Publish audio data to the session.

        Args:
            pcm_16_data: The audio data to publish.
        """
        if not self.is_running:
            return
        if not self.received_first_audio:
            self.received_first_audio = True
            self._schedule_on_system_loop(self.play_boot_sound())

        # In the future this should be replaced with polling from a queue
        self._schedule_on_system_loop(self.system_runner.publish_system_input("audio_input", pcm_16_data))
        if self.log_writer:
            # TODO log Opus data
            self.log_writer.write_input_audio(pcm_16_data, int(datetime.now(UTC).timestamp() * 1e9))

    async def publish_input_video_traced(self, image: TimestampedImage) -> None:
        """Publish video data to the session.

        Args:
            image: Timestamped RGB image data in channel, height, width format.
        """
        image.reception_timestamp_s = asyncio.get_running_loop().time()
        with _TRACER.start_as_current_span("Publish image", kind=trace.SpanKind.SERVER):
            await self.system_runner.publish_system_input("image_input", image)

        # Send a thumbnail JPEG to the session logger for the live video feed.
        # Only encode when someone is actually watching — JPEG encoding is expensive
        # and blocks the IO loop.
        sl = self.session_logger
        if sl is not None and (sl.has_clients or sl.video_requested):
            pil_image = PIL.Image.fromarray(image.image)
            pil_image.thumbnail((480, 480))
            buf = io.BytesIO()
            pil_image.save(buf, format="JPEG", quality=60)
            sl.video_frame(base64.b64encode(buf.getvalue()).decode("ascii"))

    def publish_input_video(self, image: TimestampedImage) -> None:
        """Publish video data to the session.

        Args:
            image: Timestamped RGB image data in channel, height, width format.
        """
        if not self.is_running:
            return
        # In the future this should be replaced with polling from a queue
        self._schedule_on_system_loop(self.publish_input_video_traced(image))

    def publish_input_data(self, data: cloud_interface_pb2.RobotToCloudData) -> None:
        """Publish robot data (like battery level) to the session.

        Args:
            data: Data from the robot.
        """
        if not self.is_running:
            return
        if self.log_writer:
            self.log_writer.write_input_data(data, int(datetime.now(UTC).timestamp() * 1e9))
        # In the future this should be replaced with polling from a queue
        self._schedule_on_system_loop(self.system_runner.publish_system_input("message_from_robot", data))


class ThreadedSession(Session):
    """Session implementation backed by a dedicated task-system thread."""

    def __init__(
        self,
        session_id: str,
        pipeline_configuration: PipelineConfiguration,
        airtable_client: AirtableClient,
        sample_rate_hz: int = 48_000,
        io_loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        dedicated_loop = io_loop or asyncio.new_event_loop()
        super().__init__(
            session_id=session_id,
            pipeline_configuration=pipeline_configuration,
            airtable_client=airtable_client,
            sample_rate_hz=sample_rate_hz,
            io_loop=dedicated_loop,
        )
        self._system_runner_thread: threading.Thread | None = None
        self._system_runner_start_event = threading.Event()
        self._system_runner_start_error: BaseException | None = None

    async def _start_system_runner(self) -> None:
        if self._system_runner_thread is not None:
            raise RuntimeError("System runner thread is already running.")

        system_loop = self.system_runner.io_loop
        if system_loop.is_running():
            raise RuntimeError("ThreadedSession requires a non-running dedicated io_loop.")
        self._system_runner_start_error = None
        self._system_runner_start_event.clear()

        def thread_target() -> None:
            asyncio.set_event_loop(system_loop)

            async def start_system_runner_on_thread() -> None:
                try:
                    await self.system_runner.start()
                except Exception as error:  # noqa: BLE001
                    self._system_runner_start_error = error
                    system_loop.stop()
                finally:
                    self._system_runner_start_event.set()

            system_loop.create_task(start_system_runner_on_thread())
            system_loop.run_forever()

        self._system_runner_thread = threading.Thread(target=thread_target, daemon=True)
        self._system_runner_thread.start()
        await asyncio.to_thread(self._system_runner_start_event.wait)

        if self._system_runner_start_error is not None:
            self._system_runner_thread.join(timeout=5)
            self._system_runner_thread = None
            raise RuntimeError("Failed to start threaded system runner.") from self._system_runner_start_error

    def _stop_system_runner(self) -> None:
        system_runner_thread = self._system_runner_thread
        if system_runner_thread is None:
            return

        with contextlib.suppress(Exception):
            stop_future = asyncio.run_coroutine_threadsafe(self.system_runner.stop(), self.system_runner.io_loop)
            stop_future.result(timeout=5.0)
        with contextlib.suppress(RuntimeError):
            self.system_runner.io_loop.call_soon_threadsafe(self.system_runner.io_loop.stop)

        if threading.current_thread() is not system_runner_thread:
            system_runner_thread.join(timeout=5)
        self._system_runner_thread = None

    def _schedule_on_system_loop(self, coroutine: Coroutine[object, object, object]) -> None:
        try:
            asyncio.run_coroutine_threadsafe(coroutine, self.system_runner.io_loop)
        except RuntimeError:
            coroutine.close()
