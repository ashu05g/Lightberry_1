import asyncio
import contextlib

import aiohttp

from brains_server.brains.message_types import TimestampedImage, Transcript
from brains_server.brains.shared_context import VisualSceneSummaryCache
from brains_server.task_system.task import Subscribe, SubscribeOptional, Task, TaskConfig
from brains_server.utils.image_encoding import encode_image_as_base64_jpeg_url


class VisualSummaryGeneratorConfig(TaskConfig):
    """Visual summary generator configuration."""

    #: The API key to use for Moondream access.
    moondream_api_key: str


class VisualSummaryGenerator(Task):
    """Generate a summary of the visual scene."""

    config: VisualSummaryGeneratorConfig

    async def on_start(self) -> None:
        """Initialize task state on start."""
        self._exit_stack = contextlib.AsyncExitStack()
        self._client = await self._exit_stack.enter_async_context(aiohttp.ClientSession())

    async def on_stop(self) -> None:
        """Clean up task state on stop."""
        await self._exit_stack.aclose()

    async def process_transcript(
        self,
        verbal_input: Subscribe[Transcript],
        latest_image: SubscribeOptional[TimestampedImage],
    ) -> None:
        """Process an image whenever a new transcript comes in."""
        future = VisualSceneSummaryCache.create_summary_future(verbal_input)
        if latest_image is None:
            self.logger.debug("No image available to generate visual summary.")
            future.set_result("No camera image available - your cameras might be offline.")
            return

        image_url = encode_image_as_base64_jpeg_url(latest_image.image)
        summary_coro = self.generate_summary(image_url)
        answer_coro = self.query(verbal_input.text, image_url)
        summary, answer = await asyncio.gather(summary_coro, answer_coro)

        # Cache the visual summary in the shared context
        future.set_result(f"""\
The visual brain generated the following information about the user's query: "{answer.strip()}"

# Camera image summary

{summary.strip()}
""")

    async def generate_summary(self, image_url: str) -> str:
        """Generate a visual summary for the given image URL."""
        async with (
            aiohttp.ClientSession() as client,
            client.post(
                "https://api.moondream.ai/v1/caption",
                headers={"X-Moondream-Auth": self.config.moondream_api_key, "Content-Type": "application/json"},
                json={"image_url": image_url, "length": "normal", "stream": False},
            ) as response,
        ):
            if response.status != 200:
                raise RuntimeError(f"Failed to get visual summary from Moondream API: {await response.text()}")
            response_json = await response.json()
            return response_json.get("caption", "")

    async def query(self, question: str, image_url: str) -> str:
        """Use the Moondream query API to answer a question about an image."""
        async with (
            aiohttp.ClientSession() as client,
            client.post(
                "https://api.moondream.ai/v1/query",
                headers={"X-Moondream-Auth": self.config.moondream_api_key, "Content-Type": "application/json"},
                json={"image_url": image_url, "question": question, "stream": False},
            ) as response,
        ):
            if response.status != 200:
                raise RuntimeError(f"Failed to get visual summary from Moondream API: {await response.text()}")
            response_json = await response.json()
            return response_json.get("answer", "")
