"""Person recognition task using AWS Rekognition."""

import asyncio
import contextlib
import dataclasses

import google.protobuf.timestamp_pb2

from brains_server.brains.detection_enrichment_task import EnrichedPersonDetection
from brains_server.brains.image_detection_aligner import ImageDetectionPair
from brains_server.brains.shared_context import RegisteredFaceIds
from brains_server.external_services.aws import AwsConfig
from brains_server.task_system.task import Publisher, Subscribe, Task, TaskConfig
from brains_server.utils.image_encoding import encode_image_as_jpeg
from lightberry.v1 import cloud_interface_pb2


class PersonRecognitionTaskConfig(TaskConfig):
    """Configuration for the person recognition task."""

    #: AWS configuration for Rekognition access.
    aws: AwsConfig
    #: Rekognition collection ID to search faces against.
    rekognition_collection_id: str = "lightberry_faces"
    #: Minimum confidence threshold for face matches (0-1).
    match_confidence_threshold: float = 0.8
    #: Minimum confidence threshold for face detections (0-1).
    face_detection_confidence_threshold: float = 0.9
    #: Initial backoff duration in seconds after a failed identification attempt.
    initial_backoff_seconds: float = 1.0
    #: Maximum backoff duration in seconds.
    max_backoff_seconds: float = 60.0
    #: Minimum distance before considering a person close enough to identify.
    min_distance_meters: float = 2.5


@dataclasses.dataclass
class IdentifiedPerson:
    """Recognized identity attached to one tracked person."""

    #: The track ID of the detected person.
    track_id: int
    #: Timestamp of the source image in nanoseconds.
    timestamp_ns: int
    #: The identified person ID from Rekognition, or None if not recognized.
    person_id: str | None
    #: The person's name, or None if not recognized.
    full_name: str | None

    @property
    def display_name(self) -> str | None:
        """Return the person's display name, or None if unrecognized."""
        return self.full_name


@dataclasses.dataclass
class TrackBackoffState:
    """Backoff state for a track that failed identification."""

    #: Timestamp in nanoseconds when the next retry is allowed.
    next_retry_ns: int
    #: Current backoff duration in seconds (doubles after each failure).
    current_backoff_seconds: float


@dataclasses.dataclass
class PersonRecognitionTaskState:
    """State for the person recognition task."""

    #: Mapping of track ID to identified person ID.
    identified_tracks: dict[int, IdentifiedPerson] = dataclasses.field(default_factory=dict)
    #: Backoff state for tracks that failed identification.
    track_backoff: dict[int, TrackBackoffState] = dataclasses.field(default_factory=dict)


class PersonRecognitionTask(Task):
    """Apply identities to tracks using facial recognition.

    When tracks come in that are not already identified, we crop the people and send them to a facial recognition
    service. If a match is found, we assign the identity to the track, but if no match is found we back off
    exponentially and retry later.
    """

    config: PersonRecognitionTaskConfig
    state: PersonRecognitionTaskState

    async def on_start(self) -> None:
        """Initialize task state on start."""
        self._exit_stack = contextlib.AsyncExitStack()
        self._session = self.config.aws.create_session()
        self._client = await self._exit_stack.enter_async_context(self._session.client("rekognition"))

    async def on_stop(self) -> None:
        """Clean up task state on stop."""
        await self._exit_stack.aclose()

    async def process_track_in_image(
        self,
        enriched_person_detection: EnrichedPersonDetection,
        aligned: ImageDetectionPair,
        track_identities: Publisher[dict[int, IdentifiedPerson]],
        message_to_robot: Publisher[cloud_interface_pb2.CloudToRobotData],
    ) -> None:
        """Process incoming images with detections to identify people."""
        detection = enriched_person_detection.detection

        # Skip already identified tracks
        if (existing := self.state.identified_tracks.get(detection.track_id)) and existing.person_id is not None:
            return

        if enriched_person_detection.distance_meters > self.config.min_distance_meters:
            self.logger.debug(
                "Skipping identification for track %d at distance %.2f meters (above %.2f meter threshold)",
                detection.track_id,
                enriched_person_detection.distance_meters,
                self.config.min_distance_meters,
            )
            return

        # Skip tracks that are in backoff period
        if (
            backoff := self.state.track_backoff.get(detection.track_id)
        ) and aligned.timestamp_ns < backoff.next_retry_ns:
            self.logger.debug(
                "Skipping identification for track %d, waiting %d ns",
                detection.track_id,
                backoff.next_retry_ns - aligned.timestamp_ns,
            )
            return

        # Extract bounding box
        bounding_box_2d = detection.bounding_box_2d
        if (
            aligned.image.shape[1] * bounding_box_2d.width <= 64
            or aligned.image.shape[0] * bounding_box_2d.height <= 64
        ):
            self.logger.debug("Skipping small bounding box for track %d", detection.track_id)
            return

        # Crop person from image
        cropped = enriched_person_detection.crop_from_image(aligned.image)

        # Encode as JPEG
        try:
            jpeg_bytes = encode_image_as_jpeg(cropped)
        except ValueError:
            self.logger.exception("Failed to encode cropped image for track %d", detection.track_id)
            return

        # Search for face in Rekognition
        with self.tracer.start_as_current_span("Rekognition Search Face"):
            identified_person_msg = await self._search_face(detection.track_id, jpeg_bytes)

        if identified_person_msg is None or identified_person_msg.person_id is None:
            # Update backoff state with exponential increase
            self._apply_backoff(detection.track_id, aligned.timestamp_ns)
            if identified_person_msg is not None:
                identified_person_msg.timestamp_ns = aligned.timestamp_ns
                self.state.identified_tracks[detection.track_id] = identified_person_msg
            return

        # Successfully identified - clear any backoff state
        self.state.track_backoff.pop(detection.track_id, None)
        identified_person_msg.timestamp_ns = aligned.timestamp_ns
        self.state.identified_tracks[detection.track_id] = identified_person_msg

        cloud_to_robot_msg = cloud_interface_pb2.CloudToRobotData(
            identity_data=cloud_interface_pb2.IdentityData(
                timestamp=google.protobuf.timestamp_pb2.Timestamp().FromNanoseconds(  # type: ignore[unresolved-attribute]
                    aligned.timestamp_ns
                ),
                track_id=detection.track_id,
                identity_id=identified_person_msg.person_id or "",
                full_name=identified_person_msg.full_name or "",
            )
        )

        await asyncio.gather(
            track_identities.publish(self.state.identified_tracks), message_to_robot.publish(cloud_to_robot_msg)
        )

    async def process_aligned_image(
        self,
        aligned: Subscribe[ImageDetectionPair],
        track_identities: Publisher[dict[int, IdentifiedPerson]],
        message_to_robot: Publisher[cloud_interface_pb2.CloudToRobotData],
    ) -> None:
        """Process aligned image and detection data to identify people.

        Args:
            aligned: The aligned image and scene description data.
            track_identities: Publisher to emit identification results.
            message_to_robot: Publisher to send identity data to the robot.
        """
        await asyncio.gather(
            *(
                self.process_track_in_image(detection, aligned, track_identities, message_to_robot)
                for detection in aligned.enriched_scene_description.person_detection
            )
        )

    def _apply_backoff(self, track_id: int, current_timestamp_ns: int) -> None:
        """Apply exponential backoff for a failed identification attempt.

        Args:
            track_id: The track ID that failed identification.
            current_timestamp_ns: Current timestamp in nanoseconds.
        """
        if existing := self.state.track_backoff.get(track_id):
            # Double the backoff, capped at max
            new_backoff = min(existing.current_backoff_seconds * 2, self.config.max_backoff_seconds)
        else:
            new_backoff = self.config.initial_backoff_seconds

        self.state.track_backoff[track_id] = TrackBackoffState(
            next_retry_ns=current_timestamp_ns + int(new_backoff * 1e9),
            current_backoff_seconds=new_backoff,
        )

    async def _search_face(self, track_id: int, image_bytes: bytes) -> IdentifiedPerson | None:
        """Search for a face in the Rekognition collection.

        Args:
            track_id: The track ID of the detected person.
            image_bytes: JPEG encoded image bytes.

        Returns:
            An `IdentifiedPerson` object if a face was detected, otherwise None.
            If a face was detected but not matched, returns an `IdentifiedPerson` with `person_id=None`.
        """
        try:
            # See https://docs.aws.amazon.com/rekognition/latest/APIReference/API_SearchFacesByImage.html
            response = await self._client.search_faces_by_image(
                CollectionId=self.config.rekognition_collection_id,
                Image={"Bytes": image_bytes},
                # Return up to 3 matches so a close secondary match can serve as fallback
                # if the top match is not in the registered set.
                MaxFaces=3,
                QualityFilter="NONE",
                FaceMatchThreshold=self.config.match_confidence_threshold * 100.0,
            )

            if response.get("SearchedFaceConfidence", 0.0) < self.config.face_detection_confidence_threshold * 100.0:
                return None  # No face detected with sufficient confidence so skip this one and try again later

            identified_person = IdentifiedPerson(
                track_id=track_id,
                person_id=None,
                full_name=None,
                timestamp_ns=0,  # Filled in by caller
            )

            registered = RegisteredFaceIds.get()

            # Iterate through all matches (sorted by similarity) and pick the best registered one
            for match in response.get("FaceMatches", []):
                external_id = match["Face"].get("ExternalImageId", None)
                if external_id is None:
                    continue

                if display_name := registered.get(external_id):
                    similarity = match.get("Similarity", 0.0)
                    self.logger.info("Face matched registered identity %s (similarity=%.1f%%)", external_id, similarity)
                    identified_person.person_id = external_id
                    identified_person.full_name = display_name
                    break
            else:
                # No match found in registered set
                if response.get("FaceMatches"):
                    unregistered = [m["Face"].get("ExternalImageId", "?") for m in response["FaceMatches"]]
                    self.logger.info(
                        "Face matched %s but none are in registered_face_ids, treating as unrecognized", unregistered
                    )

        except self._client.exceptions.InvalidParameterException:
            return None  # No face detected
        except Exception:
            self.logger.exception("Rekognition search failed")
        else:
            return identified_person
        return None
