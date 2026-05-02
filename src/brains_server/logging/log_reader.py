import io
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import fsspec
import mcap.decoder
import mcap.reader
import mcap.records
import numpy as np
from google.protobuf import descriptor_pool, message_factory
from mcap.well_known import MessageEncoding

from brains_server.logging.log_writer import CREATE_SESSION_REQUEST_TOPIC
from lightberry.v1 import cloud_interface_pb2


class LogReader:
    """Reader for log files."""

    def __init__(self, mcap_reader: mcap.reader.McapReader) -> None:
        """Constructor.

        You should not call this directly; use `make_log_reader` instead.

        Args:
            mcap_reader: The underlying MCAP reader.
        """
        self._reader = mcap_reader

    def get_create_session_request(self) -> cloud_interface_pb2.CreateSessionRequest | None:
        """Get the `CreateSessionRequest` from the log."""
        if create_session_request := next(self.iter_messages([CREATE_SESSION_REQUEST_TOPIC]), None):
            return create_session_request.decoded_message
        return None

    def get_message_count(self) -> int | None:
        """Get statistics about the log."""
        return statistics.message_count if (statistics := self.get_statistics()) else None

    def get_statistics(self) -> mcap.records.Statistics | None:
        """Get statistics about the log."""
        return summary.statistics if (summary := self._reader.get_summary()) else None

    def iter_messages(self, channels: list[str] | None = None) -> Iterator[mcap.reader.DecodedMessageTuple]:
        """Iterate over all messages in the log."""
        return self._reader.iter_decoded_messages(channels)


class DecoderFactory(mcap.decoder.DecoderFactory):
    """Decoder factory for log reader."""

    def __init__(self) -> None:
        self._descriptor_pool: descriptor_pool.DescriptorPool = descriptor_pool.Default()

    def decoder_for(self, message_encoding: str, schema: mcap.records.Schema | None) -> Callable[[bytes], Any] | None:
        """Find the decoder for a given message encoding and schema."""
        if schema is None:
            return None
        if message_encoding == "raw":
            match schema.name:
                case "lightberry.Pcm16Audio":
                    return lambda data: np.frombuffer(data, dtype=np.int16)
                case _:
                    return lambda x: x
        if message_encoding == MessageEncoding.Protobuf:
            descriptor = self._descriptor_pool.FindMessageTypeByName(schema.name)
            protobuf_class = message_factory.GetMessageClass(descriptor)
            return lambda data: protobuf_class().FromString(data)
        return None


@contextmanager
def make_log_reader(path_or_file: str | Path | io.IOBase) -> Generator[LogReader]:
    """Context manager to create a `LogReader`."""
    if isinstance(path_or_file, (str, Path)):
        with fsspec.open(str(path_or_file), "rb") as file_reader:
            mcap_reader = mcap.reader.make_reader(file_reader, decoder_factories=[DecoderFactory()])
            yield LogReader(mcap_reader)
    else:
        reader = mcap.reader.make_reader(path_or_file, decoder_factories=[DecoderFactory()])  # type: ignore[arg-type]
        yield LogReader(reader)
