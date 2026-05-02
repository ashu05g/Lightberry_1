import dataclasses
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

from brains_server.task_system.task import PublishTo, Subscribe, Task, dont_instrument
from brains_server.utils.data_types import ImageDataHWC
from lightberry.v1 import object_detection_pb2, scene_description_pb2

# 11.46 degrees is approximately 0.2 radians
_MAX_LOOKING_ANGLE_DEGREES: Final = 11.46
_MAX_LOOKING_ANGLE_RADIANS: Final = np.deg2rad(_MAX_LOOKING_ANGLE_DEGREES).item()
_HEAD_POSITION_Z_OFFSET_METERS: Final = 0.55


@dataclasses.dataclass(frozen=True)
class EnrichedDetection:
    """Detection enriched with shared semantic information."""

    #: Original detection payload from the scene description.
    detection: object_detection_pb2.ObjectDetection
    #: 3D distance from the robot origin to the detection position.
    distance_meters: float

    def crop_from_image(self, image: ImageDataHWC) -> ImageDataHWC:
        """Crop this detection from an image using normalized 2D bounding box coordinates."""
        image_height, image_width = image.shape[:2]
        bounding_box = self.detection.bounding_box_2d
        x1 = round((bounding_box.center_x - bounding_box.width / 2) * image_width)
        y1 = round((bounding_box.center_y - bounding_box.height / 2) * image_height)
        x2 = round((bounding_box.center_x + bounding_box.width / 2) * image_width)
        y2 = round((bounding_box.center_y + bounding_box.height / 2) * image_height)
        return image[y1:y2, x1:x2]


@dataclasses.dataclass(frozen=True)
class EnrichedPersonDetection(EnrichedDetection):
    """Person detection enriched with gaze semantics."""

    #: Angular offset between head-forward direction and the robot direction.
    angular_distance_to_robot_radians: float | None

    def is_looking_at_robot(self, max_angle_radians: float = _MAX_LOOKING_ANGLE_RADIANS) -> bool:
        """Return whether the person appears to be looking toward the robot."""
        return (
            self.angular_distance_to_robot_radians is not None
            and self.angular_distance_to_robot_radians <= max_angle_radians
        )


@dataclasses.dataclass(frozen=True)
class EnrichedSceneDescription:
    """Scene description enriched with per-detection semantic fields."""

    #: Original scene description payload.
    scene_description: scene_description_pb2.SceneDescription
    #: Person detections enriched with distance and gaze semantics.
    person_detection: list[EnrichedPersonDetection]
    #: Non-person detections enriched with distance and gaze semantics.
    object_detection: list[EnrichedDetection]


def _normalize_vector(vector: npt.NDArray[np.float64]) -> npt.NDArray[np.float64] | None:
    """Normalize a vector to a unit vector."""
    if (magnitude := np.linalg.norm(vector)) != 0:
        return vector / magnitude
    return None


def _gaze_angular_distance_to_robot_radians(detection: object_detection_pb2.ObjectDetection) -> float | None:
    """Compute the angular distance between the detection's head angle and the robot."""
    if not detection.HasField("human_properties"):
        return None
    if not detection.human_properties.HasField("head"):
        return None
    head = detection.human_properties.head
    if not head.HasField("position") or not head.HasField("orientation"):
        return None

    # Rotate local +X (forward) axis by head orientation quaternion.
    x = head.orientation.x
    y = head.orientation.y
    z = head.orientation.z
    w = head.orientation.w
    head_forward = _normalize_vector(
        np.array(
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y + z * w),
                2.0 * (x * z - y * w),
            ],
            dtype=np.float64,
        )
    )
    if head_forward is None:
        return None

    to_robot = _normalize_vector(
        np.array(
            [
                -head.position.x,
                -head.position.y,
                -(head.position.z - _HEAD_POSITION_Z_OFFSET_METERS),
            ],
            dtype=np.float64,
        )
    )
    if to_robot is None:
        return None

    clamped_dot_product = np.clip(np.dot(head_forward, to_robot), -1.0, 1.0)
    return np.arccos(clamped_dot_product).item()


class DetectionEnrichmentTask(Task):
    """Transform scene detections into enriched semantic representations."""

    @dont_instrument
    async def enrich_detections(
        self, scene_description: Subscribe[scene_description_pb2.SceneDescription]
    ) -> PublishTo[EnrichedSceneDescription, Literal["enriched_scene_description"]]:
        """Enrich detections with distance and gaze metrics."""
        person_detection: list[EnrichedPersonDetection] = []
        object_detection: list[EnrichedDetection] = []

        for detection in scene_description.detections:
            distance_meters = np.linalg.norm(
                np.array([detection.position.x, detection.position.y, detection.position.z], dtype=np.float64)
            ).item()
            if detection.object_type == object_detection_pb2.ObjectType.OBJECT_TYPE_PERSON:
                person_detection.append(
                    EnrichedPersonDetection(
                        detection=detection,
                        distance_meters=distance_meters,
                        angular_distance_to_robot_radians=_gaze_angular_distance_to_robot_radians(detection),
                    )
                )
            else:
                object_detection.append(
                    EnrichedDetection(
                        detection=detection,
                        distance_meters=distance_meters,
                    )
                )

        return EnrichedSceneDescription(
            scene_description=scene_description,
            person_detection=person_detection,
            object_detection=object_detection,
        )
