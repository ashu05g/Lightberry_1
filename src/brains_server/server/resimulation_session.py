import abc
import argparse
import asyncio
import logging
import sys
import time
import wave
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import av
import av.error
import numpy as np
from dotenv import load_dotenv
from tqdm import tqdm
from ulid import ULID

from brains_server.brains.message_types import TimestampedImage
from brains_server.brains.pipeline_configuration import PipelineConfiguration, get_pipeline
from brains_server.db.runtime import DatabaseRuntime
from brains_server.external_services.airtable import AirtableClient
from brains_server.external_services.open_telemetry import set_up_opentelemetry_exporter
from brains_server.logging.log_reader import LogReader, make_log_reader
from brains_server.logging.log_writer import (
    INPUT_AUDIO_TOPIC,
    INPUT_DATA_TOPIC,
    INPUT_TOPICS,
    INPUT_VIDEO_TOPIC,
    make_log_writer,
)
from brains_server.server.session import ThreadedSession
from brains_server.utils.data_types import ImageDataHWC, PcmAudioSamples
from brains_server.utils.debug_logging import setup_debug_logging
from lightberry.v1 import cloud_interface_pb2

_LOGGER = logging.getLogger(__name__)


class ResimulationSession(ThreadedSession):
    """A resimulation session."""

    def __init__(
        self,
        output_file: Path,
        session_id: str,
        pipeline_configuration: PipelineConfiguration,
        airtable_client: AirtableClient,
        sample_rate_hz: int,
        io_loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        """Constructor.

        Args:
            output_file: Output log file.
            session_id: ID for the session.
            pipeline_configuration: The pipeline to run.
            airtable_client: Airtable client for downstream services.
            repositories: Database-backed repositories for downstream services.
            sample_rate_hz: The sample rate of the input audio.
            io_loop: Event loop used by the task system runner.
        """
        super().__init__(
            session_id,
            pipeline_configuration,
            airtable_client=airtable_client,
            sample_rate_hz=sample_rate_hz,
            io_loop=io_loop,
        )
        self._output_file = output_file

        #: The simulated time. This is driven forward by the input audio.
        self.simulated_time_s = 0.0
        self.output_audio_length_s = 0.0

    @classmethod
    async def create_from_device(
        cls,
        output_file: Path,
        airtable_client: AirtableClient,
        sample_rate_hz: int,
        create_session_request: cloud_interface_pb2.CreateSessionRequest,
        io_loop: asyncio.AbstractEventLoop | None = None,
    ) -> ResimulationSession:
        """Create a resimulation session from a device ID.

        Args:
            output_file: The output wave file path.
            airtable_client: The Airtable client used to build the pipeline.
            repositories: Database repositories for session startup.
            sample_rate_hz: The session audio sample rate.
            create_session_request: The session creation request to replay.
            io_loop: The task-system event loop.

        Returns:
            The initialized resimulation session.
        """
        pipeline = await get_pipeline(airtable_client, create_session_request)
        if pipeline is None:
            raise ValueError("Device ID is invalid")
        return cls(
            output_file,
            f"sess_{ULID()}",
            pipeline,
            airtable_client,
            sample_rate_hz,
            io_loop=io_loop,
        )

    def publish_input_audio(self, pcm_16_data: PcmAudioSamples) -> None:
        """Publish input audio data to the session.

        Args:
            pcm_16_data: The audio data to publish.
        """
        self.simulated_time_s += len(pcm_16_data) / self.sample_rate_hz
        super().publish_input_audio(pcm_16_data)

    def publish_output_data(self, data: cloud_interface_pb2.CloudToRobotData) -> None:
        """Publish data (like tool calls) to the robot.

        Args:
            data: Data to send to the robot.
        """
        _LOGGER.info("Generated output data: %s", data)

    def publish_output_audio(self, pcm_16_data: PcmAudioSamples) -> None:
        """This is a no-op because output audio is written to the log.

        Args:
            pcm_16_data: The audio data to publish.
        """

    def stop(self, close_log: bool = False) -> None:
        """Stop the session."""
        super().stop(close_log=close_log)


class ResimulationRunner(abc.ABC):
    """Runner for `ResimulationSession`."""

    def __init__(self, event_loop: asyncio.AbstractEventLoop, sample_rate: int) -> None:
        """Constructor.

        Args:
            event_loop: An asyncio event loop.
            sample_rate: The sample rate of the input audio.
            output_file: Output file for session audio.
        """
        self._event_loop = event_loop
        self._airtable_client = event_loop.run_until_complete(AirtableClient.from_environment())
        self._database_runtime = event_loop.run_until_complete(DatabaseRuntime.from_runtime_environment())

        self.sample_rate = sample_rate

    @contextmanager
    def create_session(
        self, output_file: Path, create_session_request: cloud_interface_pb2.CreateSessionRequest
    ) -> Generator[ResimulationSession]:
        """Create the resimulation session."""
        session = self._event_loop.run_until_complete(
            ResimulationSession.create_from_device(
                output_file,
                self._airtable_client,
                self.sample_rate,
                create_session_request,
            )
        )
        with make_log_writer(output_file.with_suffix(".mcap")) as log_writer:
            self._event_loop.run_until_complete(session.start(log_writer=log_writer))
            try:
                yield session
            finally:
                session.stop(close_log=False)

    @abc.abstractmethod
    def run(self, output_file: Path) -> None:
        """Run the resimulation."""


class ResimulationAudioFileRunner(ResimulationRunner):
    """Run resimulation using an audio file as the input log."""

    def __init__(self, event_loop: asyncio.AbstractEventLoop, wave_file: wave.Wave_read) -> None:
        """Constructor.

        Args:
            event_loop: An asyncio event loop.
            wave_file: Input WAV file with 16-bit PCM audio.
        """
        if wave_file.getnchannels() != 1:
            sys.exit("Input audio must be mono PCM data.")
        if wave_file.getsampwidth() != 2:
            sys.exit("Input audio must be 16-bit PCM data.")

        self._wave_file = wave_file
        self._total_frames = wave_file.getnframes()

        super().__init__(event_loop, wave_file.getframerate())

    def run(self, output_file: Path, api_key: str = "") -> None:
        """Run the resimulation.

        Args:
            output_file: Output file for session audio.
            api_key: The API key to attach to the generated session request.
        """
        frames_per_chunk = self.sample_rate // 100
        total_chunks = (self._total_frames + frames_per_chunk - 1) // frames_per_chunk

        with (
            tqdm(total=total_chunks, unit="chunk", desc="Resimulating") as progress,
            self.create_session(
                output_file, create_session_request=cloud_interface_pb2.CreateSessionRequest(api_key=api_key)
            ) as session,
        ):
            while True:
                frames = self._wave_file.readframes(frames_per_chunk)
                if not frames:
                    break
                pcm_16_data = np.frombuffer(frames, dtype=np.int16)
                session.publish_input_audio(pcm_16_data)
                progress.update(1)
                time.sleep(len(pcm_16_data) / self.sample_rate)


class ResimulationLogFileRunner(ResimulationRunner):
    """Run resimulation using an audio file as the input log."""

    def __init__(self, event_loop: asyncio.AbstractEventLoop, log_reader: LogReader) -> None:
        """Constructor.

        Args:
            event_loop: The asyncio event loop.
            log_reader: LogReader instance for reading the log.
            api_key: The device ID.
        """
        self._log_reader = log_reader
        self._h264_codec = av.CodecContext.create("h264", "r")

        super().__init__(event_loop, sample_rate=48_000)

    def run(self, output_file: Path, api_key: str = "") -> None:
        """Run the resimulation.

        Args:
            output_file: Output file for session audio.
            api_key: The API key to use when the log lacks a session request.
        """
        last_message_time = None
        create_session_request = self._log_reader.get_create_session_request()
        if create_session_request is None:
            create_session_request = cloud_interface_pb2.CreateSessionRequest(api_key=api_key)

        with (
            tqdm(unit="chunk", desc="Resimulating", total=self._log_reader.get_message_count()) as progress,
            self.create_session(output_file, create_session_request) as session,
        ):
            for record in self._log_reader.iter_messages():
                # Ignore unrelated topics
                if record.channel.topic not in INPUT_TOPICS:
                    continue

                # Simulate time delay between messages
                if last_message_time is not None:
                    elapsed_time_s = (record.message.log_time - last_message_time) / 1_000_000_000
                    time.sleep(elapsed_time_s)
                last_message_time = record.message.log_time

                if record.channel.topic == INPUT_VIDEO_TOPIC:
                    try:
                        h264_packets = self._h264_codec.parse(record.message.data)
                        for packet in h264_packets:
                            frames = self._h264_codec.decode(packet)
                            if frames:
                                rgb_data = cast(ImageDataHWC, frames[-1].to_ndarray(format="rgb24"))
                                session.publish_input_video(TimestampedImage(rgb_data, record.message.publish_time))
                    except av.error.InvalidDataError:
                        _LOGGER.warning("Failed to parse H.264 video data.")
                elif record.channel.topic == INPUT_AUDIO_TOPIC:
                    session.publish_input_audio(record.decoded_message)
                elif record.channel.topic == INPUT_DATA_TOPIC:
                    session.publish_input_data(record.decoded_message)
                progress.update(1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Replay audio into a resimulation session.")
    parser.add_argument("--api-key", required=False, help="API key used to load the pipeline configuration.")
    parser.add_argument("--input-file", required=True, type=Path, help="Input WAV file with 16-bit PCM audio.")
    parser.add_argument("--output-file", required=True, type=Path, help="Output file for session audio.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output.")
    args = parser.parse_args(argv)

    setup_debug_logging(verbose=args.verbose)

    load_dotenv()
    set_up_opentelemetry_exporter("brains-server-resimulation")

    if args.input_file.suffix.lower() == ".wav":
        with wave.open(str(args.input_file), "rb") as wave_file:
            runner = ResimulationAudioFileRunner(asyncio.new_event_loop(), wave_file)
            runner.run(args.output_file, api_key=args.api_key)
    elif args.input_file.suffix.lower() == ".mcap":
        with make_log_reader(args.input_file) as log_reader:
            runner = ResimulationLogFileRunner(asyncio.new_event_loop(), log_reader)
            runner.run(args.output_file, api_key=args.api_key)
    else:
        sys.exit(f"Unsupported input file format {args.input_file.suffix!r}. Supported formats are .wav and .mcap")


if __name__ == "__main__":
    main()
