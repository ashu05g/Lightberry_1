import pytest

from brains_server.brains.detection_enrichment_task import (
    EnrichedDetection,
    EnrichedPersonDetection,
    EnrichedSceneDescription,
)
from brains_server.brains.gaze_engagement_task import GazeEngagementTask, GazeEngagementTaskConfig
from lightberry.v1 import object_detection_pb2, scene_description_pb2


def _person_detection(distance_meters: float, angle_radians: float | None) -> EnrichedPersonDetection:
    return EnrichedPersonDetection(
        detection=object_detection_pb2.ObjectDetection(),
        distance_meters=distance_meters,
        angular_distance_to_robot_radians=angle_radians,
    )


class TestGazeEngagementTask:
    @pytest.mark.asyncio
    async def test_counts_only_nearby_people_and_gaze_data(self) -> None:
        task = GazeEngagementTask("gaze_engagement", GazeEngagementTaskConfig(nearby_distance_threshold_meters=2.0))

        gaze_engagement = await task.process_scene_description(
            EnrichedSceneDescription(
                scene_description=scene_description_pb2.SceneDescription(),
                person_detection=[
                    _person_detection(distance_meters=1.0, angle_radians=0.10),
                    _person_detection(distance_meters=1.5, angle_radians=None),
                    _person_detection(distance_meters=3.0, angle_radians=0.10),
                ],
                object_detection=[
                    EnrichedDetection(detection=object_detection_pb2.ObjectDetection(), distance_meters=1.0)
                ],
            )
        )

        assert gaze_engagement.nearby_people_count == 2
        assert gaze_engagement.nearby_people_with_gaze_data_count == 1
        assert gaze_engagement.nearby_people_looking_at_robot_count == 1
        assert gaze_engagement.any_person_looking_at_robot is True

    @pytest.mark.asyncio
    async def test_returns_zero_counts_when_no_nearby_people_are_engaged(self) -> None:
        task = GazeEngagementTask("gaze_engagement", GazeEngagementTaskConfig(nearby_distance_threshold_meters=2.0))

        gaze_engagement = await task.process_scene_description(
            EnrichedSceneDescription(
                scene_description=scene_description_pb2.SceneDescription(),
                person_detection=[
                    _person_detection(distance_meters=4.0, angle_radians=0.10),
                    _person_detection(distance_meters=1.0, angle_radians=0.30),
                ],
                object_detection=[],
            )
        )

        assert gaze_engagement.nearby_people_count == 1
        assert gaze_engagement.nearby_people_with_gaze_data_count == 1
        assert gaze_engagement.nearby_people_looking_at_robot_count == 0
        assert gaze_engagement.any_person_looking_at_robot is False
