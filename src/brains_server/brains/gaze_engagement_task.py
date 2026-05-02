import dataclasses
from typing import Literal

from brains_server.brains.detection_enrichment_task import EnrichedSceneDescription
from brains_server.brains.message_types import GazeEngagementState
from brains_server.task_system.task import PublishTo, Subscribe, Task, TaskConfig, dont_instrument


class GazeEngagementTaskConfig(TaskConfig):
    """Gaze engagement task configuration."""

    #: The distance threshold (in meters) to consider a person "nearby".
    nearby_distance_threshold_meters: float = 2.0


@dataclasses.dataclass
class GazeEngagementTaskState:
    """Gaze engagement task state."""

    #: The latest aggregated gaze engagement state.
    gaze_engagement: GazeEngagementState = dataclasses.field(default_factory=GazeEngagementState)


class GazeEngagementTask(Task):
    """Aggregate nearby gaze signals into a compact engagement summary."""

    slog_channel = "vad"

    config: GazeEngagementTaskConfig
    state: GazeEngagementTaskState

    @dont_instrument
    async def process_scene_description(
        self, enriched_scene_description: Subscribe[EnrichedSceneDescription]
    ) -> PublishTo[GazeEngagementState, Literal["gaze_engagement"]]:
        """Summarize nearby gaze engagement for downstream decision-making."""
        nearby_people_count = 0
        nearby_people_with_gaze_data_count = 0
        nearby_people_looking_at_robot_count = 0
        nearby_people_gaze_angles_radians: list[float] = []

        for person in enriched_scene_description.person_detection:
            if person.distance_meters > self.config.nearby_distance_threshold_meters:
                continue
            nearby_people_count += 1
            if person.angular_distance_to_robot_radians is None:
                continue
            nearby_people_with_gaze_data_count += 1
            nearby_people_gaze_angles_radians.append(person.angular_distance_to_robot_radians)
            if person.is_looking_at_robot():
                nearby_people_looking_at_robot_count += 1

        updated_gaze_engagement = GazeEngagementState(
            nearby_people_count=nearby_people_count,
            nearby_people_with_gaze_data_count=nearby_people_with_gaze_data_count,
            nearby_people_looking_at_robot_count=nearby_people_looking_at_robot_count,
        )
        if updated_gaze_engagement != self.state.gaze_engagement:
            formatted_gaze_angles = ", ".join(f"{angle:.4f}" for angle in nearby_people_gaze_angles_radians) or "none"
            self.logger.debug(
                "gaze engagement updated:\n"
                "nearby_people_count=%d\n"
                "nearby_people_with_gaze_data_count=%d\n"
                "looking_at_robot_count=%d\n"
                "nearby_people_gaze_angles_radians=[%s]",
                updated_gaze_engagement.nearby_people_count,
                updated_gaze_engagement.nearby_people_with_gaze_data_count,
                updated_gaze_engagement.nearby_people_looking_at_robot_count,
                formatted_gaze_angles,
            )
        self.state.gaze_engagement = updated_gaze_engagement
        return updated_gaze_engagement
