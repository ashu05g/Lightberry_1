import numpy as np
import pytest

from brains_server.brains.detection_enrichment_task import (
    _HEAD_POSITION_Z_OFFSET_METERS,
    DetectionEnrichmentTask,
    EnrichedDetection,
    EnrichedPersonDetection,
    _gaze_angular_distance_to_robot_radians,
)
from lightberry.v1 import object_detection_pb2, pose_pb2, quaternion_pb2, scene_description_pb2, vector_pb2


def _build_person_detection(
    position: tuple[float, float, float], orientation: tuple[float, float, float, float]
) -> object_detection_pb2.ObjectDetection:
    return object_detection_pb2.ObjectDetection(
        object_type=object_detection_pb2.ObjectType.OBJECT_TYPE_PERSON,
        position=vector_pb2.Vector3d(x=position[0], y=position[1], z=position[2]),
        human_properties=object_detection_pb2.HumanProperties(
            head=pose_pb2.Pose(
                position=vector_pb2.Vector3d(x=position[0], y=position[1], z=position[2]),
                orientation=quaternion_pb2.Quaternion(
                    x=orientation[0], y=orientation[1], z=orientation[2], w=orientation[3]
                ),
            )
        ),
    )


class TestDetectionGeometry:
    @pytest.mark.parametrize(
        ("orientation", "expected_radians"),
        [
            (
                (0.0, 0.0, 1.0, 0.0),
                np.arccos(1.0 / np.linalg.norm([1.0, 0.0, _HEAD_POSITION_Z_OFFSET_METERS])),
            ),
            (
                (0.0, 0.0, 0.0, 1.0),
                np.arccos(-1.0 / np.linalg.norm([1.0, 0.0, _HEAD_POSITION_Z_OFFSET_METERS])),
            ),
        ],
    )
    def test_angular_distance_radians(
        self, orientation: tuple[float, float, float, float], expected_radians: float
    ) -> None:
        detection = _build_person_detection(position=(1.0, 0.0, 0.0), orientation=orientation)
        angular_distance = _gaze_angular_distance_to_robot_radians(detection)
        assert angular_distance == pytest.approx(expected_radians)


class TestEnrichedPersonDetection:
    @pytest.mark.parametrize(
        ("angle_radians", "is_looking_at_robot"),
        [
            (0.10, True),
            (0.30, False),
        ],
    )
    def test_is_looking_at_robot(self, angle_radians: float, is_looking_at_robot: bool) -> None:
        enriched_detection = EnrichedPersonDetection(
            detection=object_detection_pb2.ObjectDetection(),
            distance_meters=1.0,
            angular_distance_to_robot_radians=angle_radians,
        )
        assert enriched_detection.is_looking_at_robot() is is_looking_at_robot


class TestEnrichedSceneDescription:
    @pytest.mark.asyncio
    async def test_split_person_and_object_detection(self) -> None:
        person = _build_person_detection(position=(1.0, 0.0, 0.0), orientation=(0.0, 0.0, 1.0, 0.0))
        robot = object_detection_pb2.ObjectDetection(
            object_type=object_detection_pb2.ObjectType.OBJECT_TYPE_ROBOT,
            position=vector_pb2.Vector3d(x=0.0, y=2.0, z=0.0),
        )
        scene_description = scene_description_pb2.SceneDescription(detections=[person, robot])

        task = object.__new__(DetectionEnrichmentTask)
        enriched_scene_description = await DetectionEnrichmentTask.enrich_detections(task, scene_description)

        assert len(enriched_scene_description.person_detection) == 1
        assert len(enriched_scene_description.object_detection) == 1
        assert enriched_scene_description.person_detection[0].detection.object_type == person.object_type
        assert enriched_scene_description.person_detection[0].distance_meters == pytest.approx(1.0)
        assert enriched_scene_description.object_detection[0].detection.object_type == robot.object_type
        assert enriched_scene_description.object_detection[0].distance_meters == pytest.approx(2.0)


class TestCropFromImage:
    def test_center_crop(self) -> None:
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        enriched_detection = EnrichedDetection(
            detection=object_detection_pb2.ObjectDetection(
                bounding_box_2d=object_detection_pb2.BoundingBox2D(center_x=0.5, center_y=0.5, width=0.5, height=0.5)
            ),
            distance_meters=0.0,
        )
        cropped = enriched_detection.crop_from_image(image)
        assert cropped.shape == (50, 100, 3)

    def test_top_left_crop(self) -> None:
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        enriched_detection = EnrichedDetection(
            detection=object_detection_pb2.ObjectDetection(
                bounding_box_2d=object_detection_pb2.BoundingBox2D(center_x=0.25, center_y=0.25, width=0.5, height=0.5)
            ),
            distance_meters=0.0,
        )
        cropped = enriched_detection.crop_from_image(image)
        assert cropped.shape == (50, 50, 3)

    def test_full_image_crop(self) -> None:
        image = np.zeros((80, 120, 3), dtype=np.uint8)
        enriched_detection = EnrichedDetection(
            detection=object_detection_pb2.ObjectDetection(
                bounding_box_2d=object_detection_pb2.BoundingBox2D(center_x=0.5, center_y=0.5, width=1.0, height=1.0)
            ),
            distance_meters=0.0,
        )
        cropped = enriched_detection.crop_from_image(image)
        assert cropped.shape == (80, 120, 3)

    def test_small_crop(self) -> None:
        image = np.zeros((200, 200, 3), dtype=np.uint8)
        enriched_detection = EnrichedDetection(
            detection=object_detection_pb2.ObjectDetection(
                bounding_box_2d=object_detection_pb2.BoundingBox2D(center_x=0.5, center_y=0.5, width=0.1, height=0.1)
            ),
            distance_meters=0.0,
        )
        cropped = enriched_detection.crop_from_image(image)
        assert cropped.shape == (20, 20, 3)
