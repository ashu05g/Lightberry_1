import dataclasses

from brains_server.brains.detection_enrichment_task import EnrichedSceneDescription
from brains_server.brains.message_types import TextualSceneState
from brains_server.brains.person_recognition import IdentifiedPerson
from brains_server.task_system.task import Publisher, Subscribe, Task, TaskConfig, dont_instrument
from lightberry.v1 import robot_mode_pb2, robot_status_pb2


def _mode_description(mode: robot_mode_pb2.RobotMode) -> str:
    """Return a human-readable description of the robot mode."""
    match mode:
        case robot_mode_pb2.ROBOT_MODE_STAND_STATIC:
            return "You are in static standing mode"
        case robot_mode_pb2.ROBOT_MODE_DAMPING:
            return "You are in damping mode, which means your motors are hanging loose"
        case robot_mode_pb2.ROBOT_MODE_WALK:
            return "You are in walking mode"
        case robot_mode_pb2.ROBOT_MODE_ZERO_TORQUE:
            return "You are in zero torque mode, which means your motors are turned off"
        case robot_mode_pb2.ROBOT_MODE_CUSTOM:
            return "You are in a custom mode"
        case _:
            return "Your mode is unknown"


def _battery_description(level: float) -> str:
    """Return a human-readable description of the battery level."""
    if not (0.0 <= level <= 1.0):
        return "Your battery level isn't being reported correctly"
    if level <= 0.10:
        return "Your battery level is critical, you're going to shut off and fall down at any moment"
    if level <= 0.25:
        return "Your battery level is low"
    return "Your battery level is medium" if level <= 0.50 else "Your battery level is high"


def _nearby_people_description(nearby_people: list[str | None]) -> str:
    """Return a human-readable description of nearby people."""
    match len(nearby_people):
        case 0:
            return "No one is in front of you"
        case 1:
            return f"{nearby_people[0]} is in front of you" if nearby_people[0] else "1 person is in front of you"

        case _:
            description = f"{len(nearby_people)} people are in front of you"
            if identified_people := [name for name in nearby_people if name]:
                if len(identified_people) != len(nearby_people):
                    description += f", you recognize {len(identified_people)} of them:\n"
                else:
                    description += ", they are:\n"
                for person in identified_people:
                    description += f"- {person}\n"
            return description


class SceneStateTaskConfig(TaskConfig):
    """Scene state task configuration."""

    #: The distance threshold (in meters) to consider a person "nearby".
    nearby_distance_threshold_meters: float = 2.0


@dataclasses.dataclass
class SceneStateTaskState:
    """Scene state task state."""

    #: The number of people currently detected in the scene.
    people_in_scene: int = 0
    #: A list of people nearby. Each entry is either the person's name or None if unidentified.
    people_nearby: list[str | None] = dataclasses.field(default_factory=list)
    #: Track identities mapping.
    track_identities: dict[int, IdentifiedPerson] = dataclasses.field(default_factory=dict)
    #: The last scene state emitted.
    scene_state: TextualSceneState = dataclasses.field(default_factory=TextualSceneState)


class SceneStateTask(Task):
    """Task to track the current scene state and emit events."""

    config: SceneStateTaskConfig
    state: SceneStateTaskState

    async def _publish_scene_state(
        self, new_state: TextualSceneState, scene_delta: Publisher[TextualSceneState]
    ) -> None:
        """Publish the scene state if it has changed."""
        if new_state != self.state.scene_state:
            self.state.scene_state = new_state
            await scene_delta.publish(new_state)

    async def on_track_identities(
        self,
        track_identities: Subscribe[dict[int, IdentifiedPerson]],
        scene_delta: Publisher[TextualSceneState],  # noqa: ARG002
    ) -> None:
        """Process a new set of track identities."""
        self.state.track_identities = track_identities

    @dont_instrument
    async def process_scene_description(
        self,
        enriched_scene_description: Subscribe[EnrichedSceneDescription],
        scene_delta: Publisher[TextualSceneState],
    ) -> None:
        """Process a new scene description message."""
        nearby_people: list[str | None] = []
        for person in enriched_scene_description.person_detection:
            if person.distance_meters <= self.config.nearby_distance_threshold_meters:
                if identity := self.state.track_identities.get(person.detection.track_id):
                    nearby_people.append(identity.display_name)
                else:
                    nearby_people.append(None)

        nearby_people.sort(key=lambda name: name or "")
        new_state = dataclasses.replace(self.state.scene_state, nearby_people=_nearby_people_description(nearby_people))
        await self._publish_scene_state(new_state, scene_delta)

    @dont_instrument
    async def process_robot_status(
        self,
        robot_status: Subscribe[robot_status_pb2.RobotStatus],
        scene_delta: Publisher[TextualSceneState],
    ) -> None:
        """Process robot status updates for mode and battery changes."""
        new_state = dataclasses.replace(
            self.state.scene_state,
            robot_mode=_mode_description(robot_status.current_mode),
            battery_level=_battery_description(robot_status.battery_level_percent),
        )
        await self._publish_scene_state(new_state, scene_delta)
