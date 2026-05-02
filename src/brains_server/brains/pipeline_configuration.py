"""Pipeline description building from Airtable data."""

import asyncio
import dataclasses
import json
import logging
import re
import sys
from collections.abc import Collection

from brains_server.external_services.airtable import (
    AirtableClient,
    AssistantFields,
    DeviceFields,
    FaceFields,
    PipelineFields,
    VoiceFields,
)
from brains_server.external_services.open_telemetry import get_tracer
from brains_server.utils.debug_logging import setup_debug_logging
from brains_server.utils.text_cleaner import replace_unicode_characters
from lightberry.v1 import cloud_interface_pb2

_TRACER = get_tracer()
_LOGGER = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    """Error in Pipeline configuration."""


#: Regex to match template variables in the form {{var}}
_TEMPLATE_REGEX = re.compile(r"\{\{(.*?)\}\}")


def _expand_template(template: str, variables: dict[str, str]) -> str:
    """Expand a template variable with `{{var}}` using the provided variables."""

    def replace_variable(match: re.Match[str]) -> str:
        var_name = match.group(1).strip()
        if value := variables.get(var_name):
            return value
        raise PipelineError(f"Variable {var_name} not found for template expansion")

    return _TEMPLATE_REGEX.sub(replace_variable, template)


@dataclasses.dataclass
class VoiceInfo:
    """Information about a voice."""

    #: The provider name of the voice
    provider_name: str
    #: The ID of the voice
    voice_id: str
    #: The model used to generate the voice
    model: str | None
    #: The speed of the voice
    voice_speed: float


@dataclasses.dataclass
class CharacterInfo:
    """Information about a character."""

    #: The name of the character.
    name: str
    #: Description of the character.
    description: str

    #: The voice of the character
    voice: VoiceInfo

    #: System prompt for the character
    system_prompt: str
    #: Variables for the character
    variables: dict[str, str]

    #: Optional per-character VAD instructions appended to the default decider prompt
    vad_instructions: str = ""
    #: Key terms for speech-to-text to make sure they're transcribed correctly
    stt_key_terms: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class PipelineConfiguration:
    """Configuration of a pipeline."""

    #: The device identifier
    device_api_key: str
    #: Speech to text provider
    speech_to_text_model: str
    #: The default character
    default_character_id: str
    #: The available personalities
    personalities: dict[str, CharacterInfo]

    #: Descriptions of the tools available to the robot
    tool_descriptions: list[cloud_interface_pb2.ToolDescription] = dataclasses.field(default_factory=list)
    #: Mapping of registered face ExternalImageId to display name for face gating.
    registered_face_ids: dict[str, str] = dataclasses.field(default_factory=dict)
    #: Organization ID for the device (Airtable record ID), or None if unassigned.
    organization_id: str | None = None
    #: Override for the large LLM model (e.g. verbal response generation). None = use default.
    large_model: str | None = None
    #: Override for the small LLM model (e.g. verbal response decider). None = use default.
    small_model: str | None = None


def _create_key_terms(character_name: str, robot_manufacturer: str, robot_model: str, extra_keywords: str) -> list[str]:
    """Create key terms for speech-to-text based on robot information."""
    key_terms = {character_name, robot_model, "Lightberry"}
    # "High Torque Robotics" -> "High Torque"
    key_terms.add(robot_manufacturer[:-9].strip() if robot_manufacturer.endswith("Robotics") else robot_manufacturer)
    if extra_keywords:
        key_terms.update(re.split(r"\s+", extra_keywords.strip()))
    return sorted(key_terms)


async def _get_voices(airtable_client: AirtableClient, voice_ids: Collection[str]) -> dict[str, VoiceFields]:
    """Get multiple voice configurations from Airtable.

    Raises:
        PipelineError: If any of the voices are missing.

    Returns:
        A mapping of voice ID to voice configuration.
    """
    voice_tasks = [airtable_client.get_voice(voice_id) for voice_id in voice_ids]
    voice_map = {}
    for voice_id, voice in zip(voice_ids, await asyncio.gather(*voice_tasks), strict=False):
        if voice is None:
            msg = f"The voice {voice_id} is missing in Airtable"
            _LOGGER.error(msg)
            raise PipelineError(msg)
        voice_map[voice_id] = voice
    return voice_map


async def _get_characters(
    airtable_client: AirtableClient, character_ids: Collection[str]
) -> dict[str, AssistantFields]:
    """Get multiple character configurations from Airtable.

    Raises:
        PipelineError: If any of the characters are missing.

    Returns:
        A mapping of character ID to character configuration.
    """
    character_tasks = [airtable_client.get_assistant(character_id) for character_id in character_ids]
    character_map = {}
    for character_id, character in zip(character_ids, await asyncio.gather(*character_tasks), strict=False):
        if character is None:
            msg = f"The character {character_id} is missing in Airtable"
            _LOGGER.error(msg)
            raise PipelineError(msg)
        character_map[character.id] = character
    return character_map


async def _get_characters_and_voices(
    airtable_client: AirtableClient,
    device_fields: DeviceFields,
) -> tuple[PipelineFields | None, dict[str, AssistantFields], dict[str, VoiceFields], list[FaceFields]]:
    """Get multiple character and voice configurations from Airtable."""
    voices_to_load = set(device_fields.assistant_voice).union(set(device_fields.extra_assistant_voices))
    characters_to_load = set(device_fields.assistant).union(set(device_fields.available_assistants))
    pipeline_data, character_data, voice_data = await asyncio.gather(
        airtable_client.get_pipeline(device_fields.pipeline[0]),
        _get_characters(airtable_client, characters_to_load),
        _get_voices(airtable_client, voices_to_load),
    )
    face_results = await asyncio.gather(*(airtable_client.get_faces(character_id) for character_id in character_data))
    known_faces = [face for faces_for_character in face_results for face in faces_for_character]
    return pipeline_data, character_data, voice_data, known_faces


async def _get_data_for_character(
    airtable_client: AirtableClient,
    character_id: str,
) -> tuple[PipelineFields | None, dict[str, AssistantFields], dict[str, VoiceFields], list[FaceFields]]:
    """Get multiple character and voice configurations from Airtable."""
    character = await airtable_client.get_assistant(character_id)
    if character is None:
        msg = f"The character {character_id} does not exist"
        _LOGGER.error(msg)
        raise PipelineError(msg)

    if len(character.voice) != 1:
        msg = (
            f"The character {character_id} has {len(character.voice)} voices assigned in Airtable - expected exactly 1"
        )
        _LOGGER.error(msg)
        raise PipelineError(msg)
    if len(character.pipeline) != 1:
        msg = f"The character {character_id} has {len(character.pipeline)} pipelines assigned in Airtable - expected exactly 1"
        _LOGGER.error(msg)
        raise PipelineError(msg)

    pipeline_fields, voice_fields, known_faces = await asyncio.gather(
        airtable_client.get_pipeline(character.pipeline[0]),
        _get_voices(airtable_client, character.voice),
        airtable_client.get_faces(character_id),
    )
    return pipeline_fields, {character_id: character}, voice_fields, known_faces


async def get_pipeline(
    airtable_client: AirtableClient,
    create_session_request: cloud_interface_pb2.CreateSessionRequest,
) -> PipelineConfiguration | None:
    """Get the pipeline configuration from Airtable.

    Args:
        airtable_client: The Airtable client to use.
        create_session_request: The session creation request.

    Raises:
        PipelineError: If the data in the database is an unexpected format.

    Returns:
        A pipeline configuration if the device is valid and enabled, otherwise None.
    """
    with _TRACER.start_as_current_span("get_pipeline"):
        device_fields: DeviceFields | None = await airtable_client.get_device(create_session_request.api_key)
        if device_fields is None:
            _LOGGER.info("%s is not present", create_session_request.api_key)
            return None

        if (pipeline_count := len(device_fields.pipeline)) != 1:
            msg = f"Device {create_session_request.api_key} has {pipeline_count} pipelines assigned in Airtable - expected exactly 1"
            _LOGGER.error(msg)
            raise PipelineError(msg)

        if create_session_request.assistant_id:
            # If a specific character is requested, use that one
            pipeline_data, character_data, voice_data, known_faces = await _get_data_for_character(
                airtable_client, create_session_request.assistant_id
            )
            default_character_id = create_session_request.assistant_id
        else:
            # Otherwise, use the device's default character
            pipeline_data, character_data, voice_data, known_faces = await _get_characters_and_voices(
                airtable_client, device_fields
            )
            default_character_id = device_fields.assistant[0] if device_fields.assistant else next(iter(character_data))

        if pipeline_data is None:
            msg = f"The pipeline {device_fields.pipeline[0]} assigned to device {create_session_request.api_key} is missing"
            _LOGGER.error(msg)
            raise PipelineError(msg)

        robot_model = (
            robot_info.robot_model if (robot_info := create_session_request.robot_info) else None
        ) or "Unknown"
        robot_manufacturer = (
            robot_info.robot_manufacturer if (robot_info := create_session_request.robot_info) else None
        ) or "Unknown"
        personalities: dict[str, CharacterInfo] = {}
        for character_id, character in character_data.items():
            variables = {
                "robot_manufacturer": robot_manufacturer,
                "robot_model": robot_model,
            }
            for var in character.variables.splitlines():
                if "=" in var:
                    key, value = var.split("=", 1)
                    variables[key] = value
                else:
                    raise PipelineError(
                        f"Invalid variable format in character {character.name} (expected NAME=VALUE): {var!r}"
                    )
            character_voice = voice_data.get(character.voice[0])
            if character_voice is None:
                raise PipelineError(f"The voice {character.voice[0]} assigned to character {character.name} is missing")

            personalities[character_id] = CharacterInfo(
                name=character.name,
                description=character.description,
                voice=VoiceInfo(
                    provider_name=character_voice.provider_name[0],
                    voice_id=character_voice.identifier,
                    model=character_voice.model if character_voice.model.lower() != "default" else None,
                    voice_speed=character_voice.voice_speed,
                ),
                system_prompt=replace_unicode_characters(_expand_template(character.system_prompt, variables)),
                vad_instructions=character.vad_instructions.strip(),
                variables=variables,
                stt_key_terms=_create_key_terms(
                    character.name, robot_manufacturer, robot_model, extra_keywords=character.keywords
                ),
            )

        return PipelineConfiguration(
            device_api_key=create_session_request.api_key,
            speech_to_text_model=pipeline_data.speech_to_text[0],
            default_character_id=default_character_id,
            personalities=personalities,
            organization_id=device_fields.organization[0] if device_fields.organization else None,
            large_model=device_fields.large_model[0] if device_fields.large_model else None,
            small_model=device_fields.small_model[0] if device_fields.small_model else None,
            registered_face_ids={face.external_image_id: face.name for face in known_faces if face.external_image_id},
        )


async def cli(argv: list[str]) -> None:
    """CLI to get print pipeline configuration from an API key.

    Args:
        argv: Command line arguments.
    """
    if len(argv) != 2:
        sys.exit(f"Usage: {argv[0]} API_KEY")

    setup_debug_logging(verbose=True)

    client = await AirtableClient.from_environment()
    pipeline = await get_pipeline(
        client,
        cloud_interface_pb2.CreateSessionRequest(
            api_key=argv[1], robot_info={"robot_model": "Unknown", "robot_manufacturer": "Unknown"}
        ),
    )
    if pipeline is None:
        sys.exit(f"No pipeline found for {argv[1]}")
        return

    pipeline_data = dataclasses.asdict(pipeline)
    sys.stdout.write(f"{json.dumps(pipeline_data, indent=4)}\n")


if __name__ == "__main__":
    asyncio.run(cli(sys.argv))
