import argparse
import asyncio
import functools
import logging
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import cv2
import numpy as np
import pyaudio  # type: ignore[unresolved-import]
from dotenv import load_dotenv
from google.protobuf.timestamp_pb2 import Timestamp  # type: ignore[unresolved-import]
from ulid import ULID
from ultralytics import YOLO  # type: ignore[unresolved-import]
from ultralytics.engine.results import Results  # type: ignore[unresolved-import]

from brains_server.brains.message_types import TimestampedImage
from brains_server.brains.pipeline_configuration import PipelineConfiguration, get_pipeline
from brains_server.external_services.airtable import AirtableClient
from brains_server.external_services.open_telemetry import set_up_opentelemetry_exporter
from brains_server.logging.log_writer import LogWriter
from brains_server.server.session import ThreadedSession
from brains_server.utils.data_types import PcmAudioSamples
from brains_server.utils.debug_logging import setup_debug_logging
from lightberry.v1 import cloud_interface_pb2, object_detection_pb2, scene_description_pb2, vector_pb2

_LOGGER = logging.getLogger(__name__)

_SAMPLE_RATE: Final = 48_000


class LocalSession(ThreadedSession):
    """A local session."""

    def __init__(
        self,
        session_id: str,
        pipeline_configuration: PipelineConfiguration,
        airtable_client: AirtableClient,
        io_loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        """Constructor.

        Args:
            session_id: ID for the session.
            pipeline_configuration: The pipeline to run.
            airtable_client: Airtable client for downstream services.
            repositories: Database-backed repositories for downstream services.
            io_loop: Event loop used by the task system runner.
        """
        super().__init__(
            session_id,
            pipeline_configuration,
            airtable_client=airtable_client,
            sample_rate_hz=_SAMPLE_RATE,
            io_loop=io_loop,
        )

        self._output_audio_lock = threading.Lock()
        self.output_audio_data: list[PcmAudioSamples] = []

    @property
    def output_audio_lock(self) -> threading.Lock:
        """Output audio lock."""
        return self._output_audio_lock

    @classmethod
    async def create(cls, api_key: str, io_loop: asyncio.AbstractEventLoop | None = None) -> LocalSession:
        """Create a local session from an API key.

        Args:
            api_key: The API key.
            io_loop: Event loop used by the task system runner.
        """
        airtable_client = await AirtableClient.from_environment()
        if pipeline := await get_pipeline(
            airtable_client,
            cloud_interface_pb2.CreateSessionRequest(
                api_key=api_key,
                robot_info={"robot_manufacturer": "Unknown", "robot_model": "Unknown"},
            ),
        ):
            return cls(
                f"sess_{ULID()}",
                pipeline,
                airtable_client=airtable_client,
                io_loop=io_loop,
            )
        raise ValueError("API key is invalid")

    async def start(self, log_writer: LogWriter | None = None) -> None:
        """Start the session."""
        await super().start(log_writer=log_writer)

    def publish_output_audio(self, pcm_16_data: PcmAudioSamples) -> None:
        """Publish audio data generated from the session.

        Args:
            pcm_16_data: The audio data to publish.
        """
        with self._output_audio_lock:
            self.output_audio_data.append(pcm_16_data)

    def publish_output_data(self, data: cloud_interface_pb2.CloudToRobotData) -> None:
        """Publish data (like tool calls) to the robot.

        Args:
            data: Data to send to the robot.
        """
        _LOGGER.info("Cloud => Robot: %s", data)


def _publish_output_audio_to_speakers(
    session: LocalSession,
    in_data: bytes | None,  # noqa: ARG001
    frame_count: int,
    time_info: Mapping[str, float],  # noqa: ARG001
    status: int,  # noqa: ARG001
) -> tuple[bytes | None, int]:
    """Publish audio from the session to the output stream."""
    samples_needed = frame_count
    collected_samples: list[np.ndarray] = []

    with session.output_audio_lock:
        while samples_needed > 0 and session.output_audio_data:
            chunk = session.output_audio_data[0]
            if len(chunk) <= samples_needed:
                collected_samples.append(chunk)
                samples_needed -= len(chunk)
                session.output_audio_data.pop(0)
            else:
                collected_samples.append(chunk[:samples_needed])
                session.output_audio_data[0] = chunk[samples_needed:]
                samples_needed = 0

    audio_data = np.concatenate(collected_samples) if collected_samples else np.array([], dtype=np.int16)
    if len(audio_data) < frame_count:
        padding = np.zeros(frame_count - len(audio_data), dtype=np.int16)
        audio_data = np.concatenate([audio_data, padding])

    return (audio_data.tobytes(), pyaudio.paContinue)


# YOLO COCO class index for "person".
_YOLO_PERSON_CLASS: Final = 0


def _run_yolo_detection(model: YOLO, frame: np.ndarray, timestamp_ns: int) -> cloud_interface_pb2.RobotToCloudData:
    """Run YOLO on a frame and return a RobotToCloudData with person detections.

    Args:
        model: The YOLO model instance.
        frame: The video frame in HWC format.
        timestamp_ns: Timestamp of the frame in nanoseconds.

    Returns:
        A RobotToCloudData message containing a SceneDescription with person detections.
    """
    results: list[Results] = model.track(frame, persist=True, verbose=False)
    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for box_index in range(len(boxes)):
            box = boxes[box_index]
            if int(box.cls) != _YOLO_PERSON_CLASS:
                continue
            x1, y1, x2, y2 = box.xyxyn[0].tolist()

            detections.append(
                object_detection_pb2.ObjectDetection(
                    track_id=int(box.id) if box.id is not None else len(detections),
                    object_type=object_detection_pb2.OBJECT_TYPE_PERSON,
                    position=vector_pb2.Vector3d(x=0.0, y=0.0, z=1.0),
                    bounding_box_2d=object_detection_pb2.BoundingBox2D(
                        center_x=(x1 + x2) / 2,
                        center_y=(y1 + y2) / 2,
                        width=x2 - x1,
                        height=y2 - y1,
                    ),
                )
            )

    timestamp = Timestamp()
    timestamp.FromNanoseconds(timestamp_ns)
    scene = scene_description_pb2.SceneDescription(timestamp=timestamp, detections=detections)
    return cloud_interface_pb2.RobotToCloudData(scene_description=scene)


def _poll_video_device(
    session: LocalSession, video: cv2.VideoCapture, model: YOLO, stop_event: threading.Event
) -> None:
    """Poll the video device, run YOLO detection, and publish frames and detections.

    Args:
        session: The session to publish frames to.
        video: The video capture device.
        model: The YOLO model for person detection.
        stop_event: Event to signal when to stop polling.
    """
    while not stop_event.wait(timeout=0.5):
        frame_available, frame = video.read()
        if frame_available:
            timestamp_ns = int(time.time() * 1e9)
            robot_data = _run_yolo_detection(model, frame, timestamp_ns)
            session.publish_input_data(robot_data)
            session.publish_input_video(
                TimestampedImage(
                    image=frame.astype(np.uint8, copy=False),
                    timestamp_ns=timestamp_ns,
                )
            )
        else:
            _LOGGER.warning("No frame available from video device")


def _open_video_device() -> cv2.VideoCapture:
    """Open a video device.

    Returns:
        The opened video capture device.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open video device")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Play local audio and video into a simulation session.")
    parser.add_argument("--api-key", required=True, help="API key used to load the pipeline configuration.")
    parser.add_argument("--output-file", required=False, type=Path, help="Output file for session audio.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output.")
    args = parser.parse_args(argv)

    setup_debug_logging(verbose=args.verbose)

    load_dotenv()
    set_up_opentelemetry_exporter("brains-server-local")

    event_loop = asyncio.new_event_loop()
    session = event_loop.run_until_complete(LocalSession.create(api_key=args.api_key))
    video = _open_video_device()
    yolo_model = YOLO("local/yolov8n.pt")
    audio = pyaudio.PyAudio()
    input_stream = audio.open(format=audio.get_format_from_width(2), channels=1, rate=_SAMPLE_RATE, input=True)
    output_stream = audio.open(
        format=audio.get_format_from_width(2),
        channels=1,
        rate=_SAMPLE_RATE,
        stream_callback=functools.partial(_publish_output_audio_to_speakers, session),
        output=True,
    )

    video_stop_event = threading.Event()
    video_thread = threading.Thread(target=_poll_video_device, args=(session, video, yolo_model, video_stop_event))

    try:
        event_loop.run_until_complete(
            session.start(log_writer=LogWriter(args.output_file) if args.output_file else None)
        )
        video_thread.start()
        input_stream.start_stream()
        output_stream.start_stream()
        while input_stream.is_active():
            data = input_stream.read(_SAMPLE_RATE // 100)
            session.publish_input_audio(np.frombuffer(data, dtype=np.int16))
    except KeyboardInterrupt:
        pass
    finally:
        video_stop_event.set()
        video_thread.join()
        session.stop()
        input_stream.close()
        output_stream.close()
        video.release()
        audio.terminate()


if __name__ == "__main__":
    main()
