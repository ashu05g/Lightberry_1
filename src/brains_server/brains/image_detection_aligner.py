import dataclasses
from collections import deque
from typing import Final

from brains_server.brains.detection_enrichment_task import EnrichedSceneDescription
from brains_server.brains.message_types import TimestampedImage
from brains_server.task_system.task import Publisher, Subscribe, Task, dont_instrument
from brains_server.utils.data_types import ImageDataHWC

_MAX_DETECTIONS_STORED: Final = 10


@dataclasses.dataclass
class ImageDetectionPair:
    """Aligned image and scene description pair."""

    #: The timestamp of the image
    timestamp_ns: int
    #: The image
    image: ImageDataHWC
    #: The associated enriched scene description.
    enriched_scene_description: EnrichedSceneDescription


@dataclasses.dataclass
class ImageDetectionAlignerTaskState:
    """Image detection aligner state."""

    #: The conversation history
    detection_messages: deque[tuple[int, EnrichedSceneDescription]] = dataclasses.field(default_factory=deque)


class ImageDetectionAlignerTask(Task):
    """Align images to their associated scene descriptions."""

    state: ImageDetectionAlignerTaskState

    async def on_start(self) -> None:
        self.last_image: TimestampedImage | None = None

    @dont_instrument
    async def process_scene_description(
        self,
        enriched_scene_description: Subscribe[EnrichedSceneDescription],
        output: Publisher[ImageDetectionPair],
    ) -> None:
        """Process a new scene description message."""
        scene_description = enriched_scene_description.scene_description
        if len(self.state.detection_messages) > _MAX_DETECTIONS_STORED:
            self.state.detection_messages.pop()
        timestamp_ns = scene_description.timestamp.ToNanoseconds()
        self.state.detection_messages.appendleft((timestamp_ns, enriched_scene_description))

        # Check if we have a pending image to align and publish it
        if self.last_image is not None and timestamp_ns - self.last_image.timestamp_ns == 0:
            image = self.last_image
            self.last_image = None
            await output.publish(
                ImageDetectionPair(
                    timestamp_ns=image.timestamp_ns,
                    image=image.image,
                    enriched_scene_description=enriched_scene_description,
                )
            )

    async def process_image(self, image: Subscribe[TimestampedImage], output: Publisher[ImageDetectionPair]) -> None:
        """Process a new image message."""
        # Check if any stored detection message matches this image's timestamp
        for timestamp_ns, enriched_scene_description in self.state.detection_messages:
            if timestamp_ns == image.timestamp_ns:
                self.last_image = None
                await output.publish(
                    ImageDetectionPair(
                        timestamp_ns=image.timestamp_ns,
                        image=image.image,
                        enriched_scene_description=enriched_scene_description,
                    )
                )
                return
        # No matching detection found, store the image for later
        self.last_image = image
