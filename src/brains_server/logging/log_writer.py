import functools
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Final, Protocol

import google.protobuf.message
import mcap.writer
from google.protobuf.descriptor import FileDescriptor
from google.protobuf.descriptor_pb2 import FileDescriptorSet  # type: ignore[unresolved-import]
from mcap.well_known import MessageEncoding, SchemaEncoding

from brains_server.utils.data_types import PcmAudioSamples
from lightberry.v1 import cloud_interface_pb2

CREATE_SESSION_REQUEST_TOPIC: Final = "/create_session_request"
INPUT_AUDIO_TOPIC: Final = "/input/audio"
INPUT_VIDEO_TOPIC: Final = "/input/video"
INPUT_DATA_TOPIC: Final = "/input/data"
INPUT_TOPICS: Final = frozenset([INPUT_AUDIO_TOPIC, INPUT_VIDEO_TOPIC, INPUT_DATA_TOPIC])
OUTPUT_AUDIO_TOPIC: Final = "/output/audio"
OUTPUT_DATA_TOPIC: Final = "/output/data"

AUDIO_SCHEMA_NAME: Final = "lightberry.Pcm16Audio"
VIDEO_SCHEMA_NAME: Final = "lightberry.H264Video"


def _register_protobuf_schema(writer: mcap.writer.Writer, message_class: type[google.protobuf.message.Message]) -> int:
    """Register a Protobuf schema with the given MCAP writer."""
    file_descriptor_set = FileDescriptorSet()
    seen_dependencies: set[str] = set()

    def append_file_descriptor(file_descriptor: FileDescriptor) -> None:
        for dep in file_descriptor.dependencies:
            if dep.name not in seen_dependencies:
                seen_dependencies.add(dep.name)
                append_file_descriptor(dep)
        file_descriptor.CopyToProto(file_descriptor_set.file.add())

    append_file_descriptor(message_class.DESCRIPTOR.file)  # type: ignore[unresolved-attribute]

    return writer.register_schema(
        name=message_class.DESCRIPTOR.full_name,  # type: ignore[unresolved-attribute]
        encoding=SchemaEncoding.Protobuf,
        data=file_descriptor_set.SerializeToString(),
    )


class LogDataMethod[T](Protocol):
    """Type alias for a method that writes a message to the log."""

    def __call__(self, message: T, timestamp_ns: int) -> None:
        """Write a message to the log.

        Args:
            message: The message to write.
            timestamp_ns: The timestamp in nanoseconds.
        """


def _current_timestamp_ns() -> int:
    """Get the current timestamp in nanoseconds."""
    return int(time.time() * 1e9)


class LogWriter:
    """Writer for log files."""

    def __init__(self, file_path: str | Path) -> None:
        """Constructor.

        You should not call this directly; use `make_log_writer` instead.

        Args:
            file_path: Path to the log file.
        """
        self.file_path = Path(file_path) if not isinstance(file_path, Path) else file_path
        self._writer = mcap.writer.Writer(str(self.file_path))
        self._is_started = False

    def start(self) -> None:
        """Start the log writer."""
        if self._is_started:
            return

        self._is_started = True
        self._writer.start()
        self.write_input_video = self._create_byte_log_method(INPUT_VIDEO_TOPIC, VIDEO_SCHEMA_NAME)
        self.write_input_audio = self._create_pcm16_log_method(INPUT_AUDIO_TOPIC)
        self.write_output_audio = self._create_pcm16_log_method(OUTPUT_AUDIO_TOPIC)
        self.write_create_session_request = self._create_protobuf_log_method(
            CREATE_SESSION_REQUEST_TOPIC, cloud_interface_pb2.CreateSessionRequest
        )
        self.write_input_data = self._create_protobuf_log_method(INPUT_DATA_TOPIC, cloud_interface_pb2.RobotToCloudData)
        self.write_output_data = self._create_protobuf_log_method(
            OUTPUT_DATA_TOPIC, cloud_interface_pb2.CloudToRobotData
        )

    def finish(self) -> None:
        """Finish the log writer."""
        if self._is_started:
            self._writer.finish()

    def _log_protobuf(self, channel_id: int, message: google.protobuf.message.Message, timestamp_ns: int) -> None:
        """Log a Protobuf message.

        Args:
            channel_id: The channel ID.
            timestamp_ns: The timestamp in nanoseconds.
            message: The message to log.
        """
        self._writer.add_message(channel_id, timestamp_ns, message.SerializeToString(), timestamp_ns)

    def _log_bytes(self, channel_id: int, data: bytes, timestamp_ns: int) -> None:
        """Log bytes.

        Args:
            channel_id: The channel ID.
            data: The data to log.
            timestamp_ns: The timestamp in nanoseconds.
        """
        self._writer.add_message(channel_id, _current_timestamp_ns(), data, timestamp_ns)

    def _create_protobuf_log_method[T: google.protobuf.message.Message](
        self, channel_name: str, message_type: type[T]
    ) -> LogDataMethod[T]:
        """Create a method that logs Protobuf messages to the given channel.

        Args:
            channel_name: The channel name to log to.
            message_type: The Protobuf message type.

        Returns:
            A method that logs Protobuf messages.
        """
        schema = _register_protobuf_schema(self._writer, message_type)
        channel = self._writer.register_channel(
            channel_name, message_encoding=MessageEncoding.Protobuf, schema_id=schema
        )
        return functools.partial(self._log_protobuf, channel)

    def _create_byte_log_method(self, channel_name: str, schema_name: str) -> LogDataMethod[bytes]:
        """Create a method that logs byte messages to the given channel.

        Args:
            channel_name: The channel name to log to.
            schema_name: The name of the schema.

        Returns:
            A method that logs byte messages.
        """
        schema = self._writer.register_schema(data=b"", encoding=SchemaEncoding.SelfDescribing, name=schema_name)
        channel = self._writer.register_channel(channel_name, message_encoding="raw", schema_id=schema)
        return functools.partial(self._log_bytes, channel)

    def _create_pcm16_log_method(self, channel_name: str) -> LogDataMethod[PcmAudioSamples]:
        """Create a method that logs PCM16 audio messages to the given channel.

        Args:
            channel_name: The channel name to log to.

        Returns:
            A method that logs PCM16 audio messages.
        """
        schema = self._writer.register_schema(data=b"", encoding=SchemaEncoding.SelfDescribing, name=AUDIO_SCHEMA_NAME)
        channel = self._writer.register_channel(channel_name, message_encoding="raw", schema_id=schema)
        return lambda message, timestamp_ns: self._log_bytes(channel, bytes(message), timestamp_ns)


@contextmanager
def make_log_writer(path: str | Path) -> Generator[LogWriter]:
    """Context manager to create a `LogWriter` and start it."""
    log_writer = LogWriter(path)
    log_writer.start()
    try:
        yield log_writer
    finally:
        log_writer.finish()
