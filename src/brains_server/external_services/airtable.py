"""Airtable client and schema definitions for the Lightberry database."""

import functools
import logging
import os
from collections.abc import Awaitable, Callable
from typing import Any, Final, cast

import aiohttp
from opentelemetry import trace
from pydantic import BaseModel, Field

from brains_server.external_services.open_telemetry import get_tracer
from brains_server.platforms.gcp import GcpSecretAccessor

_LOGGER = logging.getLogger(__name__)
_TRACER = get_tracer()

_DEFAULT_AIRTABLE_BASE_ID: Final = "apppvmUWZwEscwcot"


class DeviceFields(BaseModel):
    """Schema for fields in the Devices table."""

    assistant: list[str] = Field(default_factory=list, alias="Assistant")
    available_assistants: list[str] = Field(default_factory=list, alias="Available Assistants")
    assistant_voice: list[str] = Field(default_factory=list, alias="Assistant Voice")
    extra_assistant_voices: list[str] = Field(default_factory=list, alias="Extra Assistant Voices")
    identifier: str = Field(default="", alias="Identifier")
    status: str = Field(default="", alias="Status")
    pipeline: list[str] = Field(default_factory=list, alias="Pipeline")
    agents: list[str] = Field(default_factory=list, alias="Agents")
    model: str = Field(default="", alias="Model")
    device_tools: str = Field(default="", alias="Device Tools")
    organization: list[str] = Field(default_factory=list, alias="Organization")

    large_model: list[str] = Field(default_factory=list, alias="Large Model")
    small_model: list[str] = Field(default_factory=list, alias="Small Model")
    session_logs_url: str = Field(default="", alias="Session Logs URL")

    model_config = {"populate_by_name": True}


class PipelineFields(BaseModel):
    """Schema for fields in the Pipelines table."""

    name: str = Field(alias="Name")
    assistants: list[str] = Field(default_factory=list, alias="Assistants")
    realtime_transcription: bool = Field(default=False, alias="Realtime Transcription")
    realtime_speech: bool = Field(default=False, alias="Realtime Speech")
    input: list[str] = Field(default_factory=list, alias="Input")
    output: list[str] = Field(default_factory=list, alias="Output")
    lift: list[str] = Field(default_factory=list, alias="Lift")
    speech_to_text: list[str] = Field(default_factory=list, alias="Speech To Text")
    turn_detection: list[str] = Field(default_factory=list, alias="Turn Detection")
    process: list[str] = Field(default_factory=list, alias="Process")
    projection: list[str] = Field(default_factory=list, alias="Projection")
    text_to_speech: list[str] = Field(default_factory=list, alias="Text To Speech")
    output_from_lift: list[str] = Field(default_factory=list, alias="Output (from Lift)")
    input_from_projection: list[str] = Field(default_factory=list, alias="Input (from Projection)")
    active: str = Field(default="", alias="active")

    model_config = {"populate_by_name": True}


class AgentFields(BaseModel):
    """Schema for fields in the Agents table."""

    name: str = Field(alias="Name")
    id: str = Field(default="", alias="id")
    assistants: list[str] = Field(default_factory=list, alias="Assistants")

    model_config = {"populate_by_name": True}


class AssistantFields(BaseModel):
    """Schema for fields in the Assistants table."""

    name: str = Field(alias="Name")
    id: str = Field(default="", alias="Id")
    additional_instructions: str = Field(default="", alias="Additional instructions")
    creator: list[str] = Field(default_factory=list, alias="Creator")
    description: str = Field(default="", alias="Description")
    emoji: str = Field(default="", alias="Emoji")
    memory: bool = Field(default=False, alias="Memory")
    pipeline: list[str] = Field(default_factory=list, alias="Pipeline")
    purpose: str = Field(default="", alias="Purpose")
    system_prompt: str = Field(default="", alias="System Prompt")
    variables: str = Field(default="", alias="Variables")
    voice: list[str] = Field(default_factory=list, alias="Voice")
    wake_sentences: str = Field(default="", alias="Wake sentences")
    welcome_greeting: str = Field(default="", alias="Welcome Greeting")
    vad_instructions: str = Field(default="", alias="VAD Instructions")
    computed_vad_instructions: str = Field(default="", alias="Computed VAD Instructions")
    keywords: str = Field(default="", alias="Keywords")
    faces: list[str] = Field(default_factory=list, alias="Faces")

    model_config = {"populate_by_name": True}


class VoiceFields(BaseModel):
    """Schema for fields in the Voices table."""

    name: str = Field(alias="Name")
    assistants: list[str] = Field(default_factory=list, alias="Assistants")
    calculation: str = Field(default="", alias="Calculation")
    creator: list[str] = Field(default_factory=list, alias="Creator")
    description: str = Field(default="", alias="Description")
    gender: str = Field(default="", alias="Gender")
    identifier: str = Field(default="", alias="Identifier")
    language: list[str] = Field(default_factory=list, alias="Language")
    price: str = Field(default="", alias="Price")
    provider_name: list[str] = Field(default_factory=list, alias="Provider Name")
    provider: list[str] = Field(default_factory=list, alias="Provider")
    model: str = Field(default="", alias="Model")
    voice_speed: float = Field(default=1.0, alias="Voice Speed")

    model_config = {"populate_by_name": True}


class FaceFields(BaseModel):
    """Schema for fields in the Faces table."""

    name: str = Field(default="", alias="Name")
    external_image_id: str = Field(default="", alias="ExternalImageId")
    organization: list[str] = Field(default_factory=list, alias="Organization")
    description: str = Field(default="", alias="Description")

    model_config = {"populate_by_name": True}


#: Type for functions that get records from Airtable
type GetRecordFunction[T] = Callable[[str], Awaitable[T | None]]


class AirtableClient:
    """Client for retrieving data from Airtable."""

    def __init__(self, database_id: str, api_key: str) -> None:
        """Initialize the Airtable client.

        Args:
            database_id: Airtable base ID
            api_key: Airtable API key for authentication
        """
        self._base_url = f"https://api.airtable.com/v0/{database_id}"
        self._api_key = api_key
        self._headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self.get_agent = cast(GetRecordFunction[AgentFields], functools.partial(self._get, "Agents", AgentFields))
        self.get_pipeline = cast(
            GetRecordFunction[PipelineFields], functools.partial(self._get, "Pipelines", PipelineFields)
        )
        self.get_device = cast(GetRecordFunction[DeviceFields], functools.partial(self._get, "Devices", DeviceFields))
        self.get_assistant = cast(
            GetRecordFunction[AssistantFields], functools.partial(self._get, "Assistants", AssistantFields)
        )
        self.get_voice = cast(GetRecordFunction[VoiceFields], functools.partial(self._get, "Voices", VoiceFields))

    @classmethod
    async def from_environment(cls) -> AirtableClient:
        """Create an Airtable client from environment variables.

        Returns:
            An initialized Airtable client.
        """
        database_id = os.getenv("AIRTABLE_BASE_ID", _DEFAULT_AIRTABLE_BASE_ID)
        api_key = await GcpSecretAccessor.get_secret("airtable-api-key", "AIRTABLE_API_KEY")
        assert api_key is not None, "airtable-api-key not found in GCP Secret Manager"
        return cls(database_id, api_key)

    async def _get[T: BaseModel](self, table_name: str, record_type: type[T], record_id: str) -> T | None:
        """Retrieve a record from a specified Airtable table.

        Args:
            table_name: The name of the Airtable table.
            record_type: The Pydantic model type used to validate the record fields.
            record_id: The Airtable record ID.

        Returns:
            The record fields if found, else `None`.
        """
        with _TRACER.start_as_current_span(f"Get {table_name} from Airtable", kind=trace.SpanKind.CLIENT):
            async with (
                aiohttp.ClientSession() as session,
                session.get(f"{self._base_url}/{table_name}/{record_id}", headers=self._headers) as response,
            ):
                if response.status == 404:
                    return None

                if response.status != 200:
                    _LOGGER.error("Airtable API error: %s for %s %s", response.status, table_name, record_id)
                    return None

                data = await response.json()
                return record_type.model_validate(data.get("fields", None))

    async def get_faces(self, character_id: str) -> list[FaceFields]:
        """Retrieve all face records linked to `character_id`.

        Args:
            character_id: Airtable record ID from the Assistants table.

        Returns:
            List of faces where the "Character ID" field contains `character_id`.
        """
        faces: list[FaceFields] = []
        offset: str | None = None
        filter_formula = f'FIND(",{character_id},", "," & ARRAYJOIN({{Character ID}}, ",") & ",")'

        with _TRACER.start_as_current_span("Get Faces from Airtable", kind=trace.SpanKind.CLIENT):
            async with aiohttp.ClientSession() as session:
                while True:
                    params: dict[str, str] = {"filterByFormula": filter_formula}
                    if offset is not None:
                        params["offset"] = offset

                    async with session.get(f"{self._base_url}/Faces", headers=self._headers, params=params) as response:
                        if response.status != 200:
                            _LOGGER.error(
                                "Airtable API error: %s while listing Faces for character %s",
                                response.status,
                                character_id,
                            )
                            return []

                        data = await response.json()
                        faces.extend(
                            FaceFields.model_validate(record.get("fields", {})) for record in data.get("records", [])
                        )

                        if not (offset := data.get("offset")):
                            return faces

    async def update(self, table_name: str, record_id: str, fields: dict[str, Any]) -> None:
        """Patch a record in a specified Airtable table.

        Args:
            table_name: The name of the Airtable table.
            record_id: The Airtable record ID.
            fields: The Airtable fields to update.
        """
        with _TRACER.start_as_current_span(f"Patch {table_name} in Airtable", kind=trace.SpanKind.CLIENT):
            async with (
                aiohttp.ClientSession() as session,
                session.patch(
                    f"{self._base_url}/{table_name}/{record_id}", headers=self._headers, json={"fields": fields}
                ) as response,
            ):
                if response.status != 200:
                    response_text = await response.text()
                    _LOGGER.error(
                        "Airtable API error: %s for %s %s: %s",
                        response.status,
                        table_name,
                        record_id,
                        response_text,
                    )
