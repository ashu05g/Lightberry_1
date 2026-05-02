"""Verbal response task package."""

import asyncio
import dataclasses
import json
import uuid
from collections.abc import AsyncIterable
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar, Final, cast

import pydantic
from openai.types.chat import ChatCompletionContentPartImageParam, ChatCompletionUserMessageParam
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk
from openai.types.chat.chat_completion_message_param import ChatCompletionMessageParam

from brains_server.brains.detection_enrichment_task import EnrichedPersonDetection
from brains_server.brains.image_detection_aligner import ImageDetectionPair
from brains_server.brains.message_types import (
    ActionRequest,
    AudioSourceMetadata,
    RobotVoiceOutput,
    TextualSceneState,
    TimestampedImage,
    Transcript,
    VerbalResponseDoneMessage,
)
from brains_server.brains.person_recognition import IdentifiedPerson
from brains_server.brains.pipeline_configuration import CharacterInfo
from brains_server.brains.shared_context import (
    Characters,
    SessionId,
    VisualSceneSummaryCache,
)
from brains_server.brains.verbal_response.tools import (
    GET_CAMERA_IMAGE_SUMMARY_TOOL_NAME,
    GET_CAMERA_IMAGE_SUMMARY_TOOL_SCHEMA,
    MOTION_CONTROL_INSTRUCTIONS,
    REGISTER_FACE_TOOL_INSTRUCTIONS,
    REGISTER_FACE_TOOL_NAME,
    REGISTER_FACE_TOOL_SCHEMA,
    SWITCH_PERSONALITY_TOOL_NAME,
    SWITCH_PERSONALITY_TOOL_SCHEMA,
    WEB_SEARCH_TOOL_INSTRUCTIONS,
    WEB_SEARCH_TOOL_NAME,
    WEB_SEARCH_TOOL_SCHEMA,
    GetCameraImageSummary,
    RegisterFaceTool,
    SwitchPersonalityTool,
    WebSearchTool,
)
from brains_server.external_services.exa import ExaConfig, ExaWebSearchService
from brains_server.external_services.face_registration import (
    FaceRegistrationConfig,
    FaceRegistrationResult,
    FaceRegistrationService,
)
from brains_server.external_services.openai import OpenAiConfig
from brains_server.task_system.task import Publisher, Subscribe, SubscribeOptional, Task, TaskConfig
from brains_server.utils.elevenlabs_audio_tags import ElevenLabsTagPropagator
from brains_server.utils.image_encoding import encode_image_as_base64_jpeg_url
from brains_server.utils.markdown_sentence_chunker import MarkdownSentenceChunker
from lightberry.v1 import cloud_interface_pb2

#: Instructions for generating the tool summary used in the system prompt.
MOTOR_CORTEX_CAPABILITIES_SUMMARY_SYSTEM_PROMPT: Final = """\
You categorize a robot's tool capabilities for a conversational assistant.

You are given a list of tools the robot can invoke. Many tools accept enumerated values \
(for example, specific pose or animation names). Each item comes with a description.

Organize everything into two top-level sections:

- **Motions** — physical actions, poses, gestures, walking, dancing, etc.
- **System settings** — non-physical controls like volume, mode switching, camera, etc.

Within each top-level section, group tool names and enumerated values into 3-7 subcategories \
by semantic intent (greetings, emotional expressions, audio, locomotion mode, etc.).

If a name contains a slash-separated namespace (e.g. "social/wave"), use the prefix as the \
subcategory name (capitalized) and list only the part after the last "/". Never print the full \
"prefix/name" form.

For each item's description: if it is short (one line), use it verbatim. If it is long, replace \
it with a one-line summary of how the item should be used.

Output format:
1. Start with one short sentence beginning with "The motor cortex gives you the ability to".
2. Then up to two sections, each introduced by a `##` heading:

   ## Motions
   - **<Subcategory>**
     - name1: short description
     - name2: short description

   ## System settings
   - **<Subcategory>**
     - name1: short description

Hard constraints:
- Use names exactly as given (after stripping any namespace prefix). Do not paraphrase, translate, abbreviate, or invent new names.
- No commentary or extra prose outside the structure above.
- If one of the two top-level sections has nothing to put in it, omit that section entirely.
"""

#: Summary to use when no motor cortex tools are available.
NO_AVAILABLE_TOOLS_SUMMARY: Final = (
    "The motor cortex does not have any available tools right now. You are not able to perform physical actions."
)

#: Instructions appended to the system prompt when the TTS model supports audio tags (e.g. eleven_v3).
AUDIO_TAGS_PROMPT: Final = (Path(__file__).parent / "audio_tags_prompt.txt").read_text()


#: Maximum age of an image in seconds to be considered fresh for multi-modal input.
IMAGE_FRESHNESS_THRESHOLD_S: Final = 2.0


def _is_actions_section(section: str | None) -> bool:
    """Check if the section name indicates an Actions section."""
    return section is not None and section.strip().lower() in frozenset(("action", "actions"))


def _switch_character_tool_instructions(characters: dict[str, CharacterInfo]) -> str:
    instructions = f"""\
If the user requests a change in personality, call the tool `{SWITCH_PERSONALITY_TOOL_NAME}` with the ID of the personality to switch to. \
If there isn't a matching personality for the type of personality requested inform the user that no such personality exists.
"""
    for character_id, character in characters.items():
        instructions += f"- {character.name} (ID {character_id}): {character.description}\n"
    return instructions


@dataclasses.dataclass
class ToolCall:
    """Parsed streaming tool call."""

    id: str
    #: The name of the tool being called.
    name: str
    #: The arguments provided to the tool call.
    arguments: str

    def parse(self) -> SwitchPersonalityTool | GetCameraImageSummary | RegisterFaceTool | WebSearchTool | None:
        """Parse the tool call arguments into a Pydantic object."""
        if self.name == SWITCH_PERSONALITY_TOOL_NAME:
            return SwitchPersonalityTool.model_validate_json(self.arguments)
        if self.name == GET_CAMERA_IMAGE_SUMMARY_TOOL_NAME:
            return GetCameraImageSummary.model_validate_json(self.arguments)
        if self.name == REGISTER_FACE_TOOL_NAME:
            return RegisterFaceTool.model_validate_json(self.arguments)
        if self.name == WEB_SEARCH_TOOL_NAME:
            return WebSearchTool.model_validate_json(self.arguments)
        return None


class VerbalResponseTaskConfig(TaskConfig):
    """Verbal response task configuration."""

    model_config: ClassVar[dict[str, bool]] = {"arbitrary_types_allowed": True}

    #: Configuration for the LLM provider
    llm_config: OpenAiConfig
    #: Tool definitions from the robot
    tool_descriptions: list[cloud_interface_pb2.ToolDescription] = pydantic.Field(default_factory=list)
    #: Whether to include camera images in multi-modal model input.
    multimodal: bool = False
    #: The model to use
    model: str = "gpt-oss-120b"
    #: Face registration config (None if face registration is not available).
    #: The service is instantiated from this config in on_start().
    face_registration_config: FaceRegistrationConfig | None = None
    #: Exa web search config. The service is instantiated from this config in on_start().
    exa_config: ExaConfig
    #: Shared repositories for persistent conversation storage and JIT identity resolution.


@dataclasses.dataclass
class VerbalResponseTaskState:
    """Verbal response task state."""

    #: The conversation history
    conversation_history: list[ChatCompletionMessageParam] = dataclasses.field(default_factory=list)
    #: The last scene state that was processed.
    last_scene_state: TextualSceneState = dataclasses.field(default_factory=TextualSceneState)
    #: The latest received scene state.
    scene_state: TextualSceneState | None = None
    #: Transcript text from aborted/ignored gate cycles. Persists across ABORT and IGNORE
    #: so the LLM can see what was said even when the robot chose not to respond.
    #: Cleared when the robot commits to history (RESPOND or LISTEN).
    accumulated_context: list[str] = dataclasses.field(default_factory=list)


def _format_prompt(user_text: str, scene_delta: str, accumulated_context: list[str] | None = None) -> str:
    content = f"""\
# World state
{scene_delta}
"""
    if accumulated_context:
        lines = "\n".join(f'- "{t}"' for t in accumulated_context)
        content += f"\n# Background\nYou heard the following earlier but did not respond:\n{lines}\n"
    if user_text:
        content += f"\n# User Input\n{user_text}"
    return content


def _format_tool_descriptions_for_summary(tool_descriptions: list[cloud_interface_pb2.ToolDescription]) -> str:
    """Format tool descriptions for capability summarization."""
    formatted_lines = []
    for tool_description in tool_descriptions:
        tool_name = tool_description.tool_name.strip()
        if description := tool_description.description.strip():
            formatted_lines.append(f"- {tool_name}: {description}")
        else:
            formatted_lines.append(f"- {tool_name}")
    return "\n".join(formatted_lines) if formatted_lines else "No tools."


class VerbalResponseTask(Task):
    """Generates verbal responses."""

    slog_channel = "llm"

    config: VerbalResponseTaskConfig
    state: VerbalResponseTaskState

    async def on_start(self) -> None:
        if SessionId.get() == "":
            raise ValueError("session_id must be non-empty")
        self._telemetry_attributes = self.config.llm_config.make_open_telemetry_attributes(self.config.model)
        self._token_counter = self.config.llm_config.make_token_counter(
            self.meter, self.config.model, task_name=self.__class__.__name__
        )
        self._openai_client = self.config.llm_config.make_client()
        self._face_registration_service: FaceRegistrationService | None = (
            FaceRegistrationService.from_config(self.config.face_registration_config)
            if self.config.face_registration_config is not None
            else None
        )
        self._web_search_service = ExaWebSearchService(self.config.exa_config)
        self.motor_cortex_capabilities_summary = (
            f"{MOTION_CONTROL_INSTRUCTIONS}{await self._generate_motor_cortex_capabilities_summary()}"
        )
        self.logger.debug("Motor cortex capabilities summary generated: %s", self.motor_cortex_capabilities_summary)

    async def on_stop(self) -> None:
        await self._openai_client.close()

    async def _generate_motor_cortex_capabilities_summary(self) -> str:
        """Generate a categorized summary of available motor cortex tools."""
        if not (tool_descriptions := self.config.tool_descriptions):
            return NO_AVAILABLE_TOOLS_SUMMARY

        response = await self._openai_client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": MOTOR_CORTEX_CAPABILITIES_SUMMARY_SYSTEM_PROMPT},
                {"role": "user", "content": _format_tool_descriptions_for_summary(tool_descriptions)},
            ],
            timeout=15.0,
        )
        self._token_counter.add_openai_usage(response.usage)
        return (response.choices[0].message.content or "").strip()

    async def update_scene_state(self, scene_state: Subscribe[TextualSceneState]) -> None:
        """Update the latest scene state."""
        self.state.scene_state = scene_state

    def generate_scene_state_description(
        self, current_scene_state: TextualSceneState | None, last_scene_state: TextualSceneState
    ) -> str:
        """Take the current scene state as a string."""
        no_major_changes = "No major changes in the scene."
        if current_scene_state is None:
            return no_major_changes

        # Update the current date only when the scene state is actually used
        current_scene_state = dataclasses.replace(current_scene_state, current_date=datetime.now(tz=UTC))
        return current_scene_state.changes(last_scene_state) or no_major_changes

    def emit_speech(
        self,
        metadata: AudioSourceMetadata,
        first_sentence_content: str | None,
        response: Publisher[RobotVoiceOutput],
        verbal_input: Transcript,
        content: str,
        chunker: MarkdownSentenceChunker,
    ) -> asyncio.Task[None]:
        """Emit a speech output request."""
        self.logger.debug("Publishing sentence: %s", content)
        return asyncio.create_task(
            response.publish(
                RobotVoiceOutput(
                    metadata=dataclasses.replace(
                        metadata,
                        first_sentence_content=first_sentence_content,
                    ),
                    input_start_timestamp_s=verbal_input.metadata.transcript_start_time_s,
                    input_end_timestamp_s=verbal_input.metadata.transcript_end_time_s,
                    chunk_to_output=content.strip(),
                    full_accumulated_text=chunker.voice_accumulated_text,
                )
            )
        )

    async def generate_verbal_response(  # noqa: PLR0915
        self,
        verbal_input: Subscribe[Transcript],
        latest_image: SubscribeOptional[TimestampedImage],
        latest_aligned: SubscribeOptional[ImageDetectionPair],
        latest_track_identities: SubscribeOptional[dict[int, IdentifiedPerson]],
        response: Publisher[RobotVoiceOutput],
        verbal_response_done: Publisher[VerbalResponseDoneMessage],
        face_registered: Publisher[str],
    ) -> None:
        """Respond to a user's verbal input."""
        user_text = verbal_input.text.strip()
        if not user_text:
            return

        prior_context = list(self.state.accumulated_context)

        scene_state_description = self.generate_scene_state_description(
            self.state.scene_state, self.state.last_scene_state
        )
        scene_state = self.state.scene_state or TextualSceneState()
        formatted_prompt = _format_prompt(user_text, scene_state_description, accumulated_context=prior_context or None)

        user_message: ChatCompletionUserMessageParam = {
            "role": "user",
            "content": [
                {"type": "text", "text": formatted_prompt},
            ],
        }

        # Fork: snapshot shared history and build a local staged buffer.
        # Only committed entries are merged back on RESPOND; other gate actions
        # commit partially or discard entirely (see _handle_non_respond_gate).
        base_history = list(self.state.conversation_history)
        staged: list[ChatCompletionMessageParam] = [user_message]
        action_request: ActionRequest | None = None

        generate = True
        spawned_tasks = []
        first_sentence_content: str | None = None
        has_multiple_sentences = False
        requested_new_character_id: str | None = None
        elevenlabs_tag_propagator = ElevenLabsTagPropagator()

        image_to_append: ChatCompletionContentPartImageParam | None = None
        # Encode a fresh camera image for multi-modal input if available
        if self.config.multimodal and latest_image is not None:
            age_s = asyncio.get_running_loop().time() - latest_image.reception_timestamp_s
            if latest_image.reception_timestamp_s > 0 and age_s <= IMAGE_FRESHNESS_THRESHOLD_S:
                image_to_append = {
                    "type": "image_url",
                    "image_url": {
                        "url": encode_image_as_base64_jpeg_url(latest_image.image),
                        "detail": "low",  # A low detail image costs 85 tokens
                    },
                }

        # If tool calls are made, we will need multiple iterations
        while generate:
            with self.tracer.start_as_current_span(
                "Response Creation Query", attributes=self._telemetry_attributes
            ) as span:
                character = Characters.get_character(requested_new_character_id or verbal_input.metadata.character_id)
                tools = [GET_CAMERA_IMAGE_SUMMARY_TOOL_SCHEMA]
                tool_instructions = [self.motor_cortex_capabilities_summary]
                if (personalities := Characters.get()) and len(personalities) > 1:
                    tools.append(SWITCH_PERSONALITY_TOOL_SCHEMA)
                    tool_instructions.append(_switch_character_tool_instructions(personalities))
                if self._face_registration_service is not None and latest_aligned is not None:
                    tools.append(REGISTER_FACE_TOOL_SCHEMA)
                    tool_instructions.append(REGISTER_FACE_TOOL_INSTRUCTIONS)
                tools.append(WEB_SEARCH_TOOL_SCHEMA)
                tool_instructions.append(WEB_SEARCH_TOOL_INSTRUCTIONS)

                messages: list[ChatCompletionMessageParam] = [
                    {
                        "role": "system",
                        "content": "\n".join([character.system_prompt, *tool_instructions]),
                    },
                    *base_history,
                    *staged,
                ]

                output_source_metadata = AudioSourceMetadata(
                    character_id=requested_new_character_id or verbal_input.metadata.character_id,
                    first_sentence_content=None,
                    scene_state=scene_state,
                    correlation_key=verbal_input.metadata.correlation_key,
                    transcript_start_time_s=verbal_input.metadata.transcript_start_time_s,
                    transcript_end_time_s=verbal_input.metadata.transcript_end_time_s,
                    staged_history=staged,
                )

                if image_to_append:
                    for message in reversed(messages):
                        if message["role"] == "user":
                            # We don't persist images in the conversation history because the size increases too much.
                            # Content may be a string or a list depending on how the message was created.
                            cast(list[object], message["content"]).append(image_to_append)
                            break

                self.logger.debug("Verbal response generation with messages: %s", json.dumps(messages, indent=2))
                span.set_attribute("gen_ai.request.body", json.dumps(messages, default=str))
                chat_completion = cast(
                    AsyncIterable[ChatCompletionChunk],
                    await self._openai_client.chat.completions.create(
                        model=self.config.model,
                        messages=messages,
                        tools=tools,
                        stream=True,
                        stream_options={"include_usage": True},
                        parallel_tool_calls=True,
                        timeout=15.0,
                    ),
                )

                markdown_chunker = MarkdownSentenceChunker()
                id_to_call: dict[str, ToolCall] = {}
                index_to_call: dict[int, ToolCall] = {}
                actions_content = ""

                has_received_first_token = False
                async for event in chat_completion:
                    if not has_received_first_token:
                        has_received_first_token = True
                        span.add_event("First token")

                    if event.usage is not None:
                        self._token_counter.add_openai_usage(event.usage)

                    if not event.choices:
                        continue

                    choice = event.choices[0]
                    if len(event.choices) != 1:
                        self.logger.info("Received multiple choices: %s", event.choices)
                        continue

                    if choice.delta and choice.delta.tool_calls:
                        for tool_call in choice.delta.tool_calls:
                            if tool_call.function is None:
                                self.logger.error("Received tool call delta with no function: %s", tool_call)
                                continue

                            if tool_call_info := index_to_call.get(tool_call.index):
                                tool_call_info.arguments += tool_call.function.arguments or ""
                            else:
                                tool_call_data = ToolCall(
                                    id=cast(str, tool_call.id),
                                    name=tool_call.function.name or "",
                                    arguments=tool_call.function.arguments or "",
                                )
                                id_to_call[tool_call_data.id] = tool_call_data
                                index_to_call[tool_call.index] = tool_call_data

                    match choice.finish_reason:
                        case "stop":
                            generate = False
                            if (remaining := markdown_chunker.flush()) and remaining.content.strip():
                                if remaining.section is None:
                                    formatted_chunk = elevenlabs_tag_propagator.format_chunk(remaining.content.strip())
                                    spawned_tasks.append(
                                        self.emit_speech(
                                            metadata=output_source_metadata,
                                            first_sentence_content=first_sentence_content,
                                            response=response,
                                            verbal_input=verbal_input,
                                            content=formatted_chunk,
                                            chunker=markdown_chunker,
                                        )
                                    )
                                    has_multiple_sentences = first_sentence_content is not None
                                elif _is_actions_section(remaining.section):
                                    actions_content += remaining.content

                            # Send full action description to motor cortex
                            if actions_content.strip():
                                self.logger.debug('Action request: "%s"', actions_content.strip(), slog_channel="tool")
                                # We don't wait for this task because it might take a long time
                                action_request = ActionRequest(
                                    invocation_id=str(uuid.uuid4()),
                                    instruction=actions_content.strip(),
                                )
                            staged.append({"role": "assistant", "content": markdown_chunker.accumulated_text})
                        case "content_filter":
                            self.logger.warning("Content filter triggered — response dropped", slog_channel="llm")
                            return
                        case "tool_calls":
                            # Record the tool calls in the staged buffer
                            staged.append(
                                {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "id": call_id,
                                            "type": "function",
                                            "function": {"name": tool_call.name, "arguments": tool_call.arguments},
                                        }
                                        for call_id, tool_call in id_to_call.items()
                                    ],
                                    "content": None,
                                }
                            )

                            # Call the tools
                            for call_id, tool_call in id_to_call.items():
                                self.logger.debug(
                                    "Tool call: %s(%s)", tool_call.name, tool_call.arguments, slog_channel="tool"
                                )
                                try:
                                    tool_call_data = tool_call.parse()
                                except pydantic.ValidationError as error:
                                    self.logger.exception("Failed to parse tool call %s", tool_call, slog_channel=False)
                                    staged.append(
                                        {"role": "tool", "tool_call_id": call_id, "content": f"Error: {error}"}
                                    )
                                    continue

                                match tool_call_data:
                                    case SwitchPersonalityTool() as switch_character_tool:
                                        new_character_name = Characters.get_character(switch_character_tool.id).name
                                        requested_new_character_id = switch_character_tool.id
                                        self.logger.info(
                                            "Personality switch requested: %s",
                                            new_character_name,
                                            slog_channel="session",
                                        )
                                        staged = [
                                            {
                                                "role": "user",
                                                "content": [
                                                    {
                                                        "type": "text",
                                                        "text": _format_prompt(
                                                            "",
                                                            f"{self.generate_scene_state_description(scene_state, TextualSceneState())}\nYou just switched personality from {character.name} to {new_character_name}.".strip(),
                                                        ),
                                                    }
                                                ],
                                            }
                                        ]
                                        base_history = []
                                    case GetCameraImageSummary():
                                        summary = await VisualSceneSummaryCache.get_summary(verbal_input)
                                        staged.append(
                                            {
                                                "role": "tool",
                                                "tool_call_id": call_id,
                                                "content": [
                                                    {
                                                        "type": "text",
                                                        "text": summary or "You cannot see out of the camera.",
                                                    }
                                                ],
                                            }
                                        )
                                    case RegisterFaceTool() as register_face_tool:
                                        result = await self._handle_register_face(
                                            register_face_tool,
                                            latest_aligned,
                                            latest_track_identities,
                                        )
                                        staged.append(
                                            {"role": "tool", "tool_call_id": call_id, "content": result.message}
                                        )
                                        if result.success and result.rekognition_face_id:
                                            await face_registered.publish(result.rekognition_face_id)
                                    case WebSearchTool() as web_search_tool:
                                        search_content = await self._handle_web_search(web_search_tool)
                                        staged.append(
                                            {"role": "tool", "tool_call_id": call_id, "content": search_content}
                                        )
                                    case None:
                                        self.logger.error("Unknown tool call name: %s", tool_call.name)
                                        staged.append(
                                            {
                                                "role": "tool",
                                                "tool_call_id": call_id,
                                                "content": f"Error: unknown tool '{tool_call.name}'",
                                            }
                                        )

                    if choice.delta and (content := choice.delta.content) is not None:
                        for chunk in markdown_chunker.add_text(content):
                            stripped_chunk = chunk.content.strip()
                            if chunk.section is None and stripped_chunk:
                                formatted_chunk = elevenlabs_tag_propagator.format_chunk(stripped_chunk)
                                span.add_event("Emitting speech chunk", {"chunk_content": stripped_chunk})
                                spawned_tasks.append(
                                    self.emit_speech(
                                        metadata=output_source_metadata,
                                        first_sentence_content=first_sentence_content,
                                        response=response,
                                        verbal_input=verbal_input,
                                        content=formatted_chunk,
                                        chunker=markdown_chunker,
                                    )
                                )
                                has_multiple_sentences = first_sentence_content is not None
                                if first_sentence_content is None:
                                    first_sentence_content = formatted_chunk
                            elif _is_actions_section(chunk.section):
                                actions_content += stripped_chunk
        VisualSceneSummaryCache.clear_summary(verbal_input)
        spawned_tasks.append(
            asyncio.create_task(
                verbal_response_done.publish(
                    VerbalResponseDoneMessage(
                        metadata=output_source_metadata,
                        has_multiple_sentences=has_multiple_sentences,
                        action_request=action_request,
                        verbal_response=markdown_chunker.voice_accumulated_text,
                        new_character_id=requested_new_character_id,
                    )
                )
            )
        )
        await asyncio.gather(*spawned_tasks, return_exceptions=True)

    async def handle_gate_acceptance(self, accepted_output: Subscribe[VerbalResponseDoneMessage]) -> None:
        """Handle feedback from the response gating task."""
        self.state.accumulated_context.clear()
        self.state.conversation_history.extend(accepted_output.metadata.staged_history)
        self.state.last_scene_state = accepted_output.metadata.scene_state

    async def _handle_web_search(self, tool: WebSearchTool) -> str:
        """Run an Exa web search and return formatted results for the LLM."""
        query = tool.query.strip()
        if not query:
            return "Error: empty search query."
        try:
            return await self._web_search_service.search(query)
        except Exception as error:
            self.logger.exception("Web search failed for query %r", query, slog_channel=False)
            return f"Web search failed: {error}"

    async def _handle_register_face(
        self,
        tool: RegisterFaceTool,
        latest_aligned: ImageDetectionPair | None,
        latest_track_identities: dict[int, IdentifiedPerson] | None,
    ) -> FaceRegistrationResult:
        """Determine the right image to register and call the registration service.

        When scene detections are available (robot mode), crops the single unidentified nearby person. On dashbboard,
        we currently return false. We need the dashboard to send mocked up scene descriptions.
        """
        assert self._face_registration_service is not None

        if latest_aligned is not None:
            # Robot mode — use scene detections to find the unidentified person.
            # Note: latest_aligned and latest_track_identities may be from different frames,
            # but this is benign because the registration service has its own duplicate checks.
            return await self._register_face_from_detections(tool, latest_aligned, latest_track_identities)

        return FaceRegistrationResult(
            success=False,
            message="I can't see anyone right now or the detection stack is not running. Please make sure the camera can see the person's face and the detection stack is running.",
        )

    async def _register_face_from_detections(
        self,
        tool: RegisterFaceTool,
        aligned: ImageDetectionPair,
        track_identities: dict[int, IdentifiedPerson] | None,
    ) -> FaceRegistrationResult:
        """Find exactly one unidentified nearby person in scene detections and register their cropped face."""
        max_distance_m = 2.5
        unidentified_detections: list[EnrichedPersonDetection] = []

        for enriched_detection in aligned.enriched_scene_description.person_detection:
            detection = enriched_detection.detection
            # Filter to nearby persons
            if enriched_detection.distance_meters > max_distance_m:
                continue

            # Skip persons already identified
            if track_identities is not None:
                identified = track_identities.get(detection.track_id)
                if identified is not None:
                    continue

            unidentified_detections.append(enriched_detection)

        if len(unidentified_detections) == 0:
            return FaceRegistrationResult(
                success=False,
                message="Everyone nearby is already recognized. There's no unidentified person to register.",
            )

        if len(unidentified_detections) > 1:
            return FaceRegistrationResult(
                success=False,
                message=(
                    "I can see multiple unrecognized people nearby and can't determine which one to register. "
                    "Please make sure only the person to register is close to me and try again."
                ),
            )

        # Exactly one unidentified person — crop and register
        cropped_image = TimestampedImage(
            image=unidentified_detections[0].crop_from_image(aligned.image), timestamp_ns=aligned.timestamp_ns
        )

        assert self._face_registration_service is not None
        return await self._face_registration_service.register(
            name=tool.name, role=tool.role, description=tool.description, image=cropped_image
        )
