"""Tests for Airtable model parsing against realistic API response snapshots."""

from brains_server.external_services.airtable import (
    AssistantFields,
    DeviceFields,
    FaceFields,
    PipelineFields,
    VoiceFields,
)

# ---------------------------------------------------------------------------
# Snapshots — representative Airtable API response ``fields`` payloads.
# These mirror the shape returned by ``GET /v0/{base}/{table}/{recordId}``.
# ---------------------------------------------------------------------------

DEVICE_SNAPSHOT = {
    "Assistant": ["recAST001"],
    "Available Assistants": ["recAST001", "recAST002"],
    "Assistant Voice": ["recVOICE01"],
    "Extra Assistant Voices": [],
    "Identifier": "dev-kitchen-001",
    "Status": "Active",
    "Pipeline": ["recPIPE01"],
    "Agents": [],
    "Model": "Unitree G1",
    "Device Tools": "",
    "Organization": ["recORG001"],
}

PIPELINE_SNAPSHOT = {
    "Name": "Default Pipeline",
    "Assistants": ["recAST001"],
    "Realtime Transcription": True,
    "Realtime Speech": True,
    "Input": [],
    "Output": [],
    "Lift": [],
    "Speech To Text": ["deepgram"],
    "Turn Detection": [],
    "Process": [],
    "Projection": [],
    "Text To Speech": ["elevenlabs"],
    "Output (from Lift)": [],
    "Input (from Projection)": [],
    "active": "true",
}

ASSISTANT_SNAPSHOT = {
    "Name": "Luna",
    "Id": "recAST001",
    "Additional instructions": "",
    "Creator": ["recUSR001"],
    "Description": "Friendly kitchen assistant",
    "Emoji": "🌙",
    "Memory": False,
    "Pipeline": ["recPIPE01"],
    "Purpose": "Help customers in the kitchen area",
    "System Prompt": "You are Luna, a friendly kitchen assistant robot.",
    "Variables": "location=kitchen\nmode=friendly",
    "Voice": ["recVOICE01"],
    "Wake sentences": "Hey Luna",
    "Welcome Greeting": "Hello! I'm Luna.",
    "Computed VAD Instructions": "",
    "Keywords": "Luna kitchen",
    "Faces": ["recFACE01", "recFACE02"],
}

VOICE_SNAPSHOT = {
    "Name": "Aria",
    "Assistants": ["recAST001"],
    "Calculation": "",
    "Creator": ["recUSR001"],
    "Description": "Warm female voice",
    "Gender": "Female",
    "Identifier": "aria-voice-id-123",
    "Language": ["English"],
    "Price": "",
    "Provider Name": ["ElevenLabs"],
    "Provider": ["recPROV01"],
}

FACE_SNAPSHOT = {
    "Name": "John Smith",
    "ExternalImageId": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
    "Organization": ["recORG001"],
    "Description": "Head of Engineering",
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestDeviceFieldsSnapshot:
    def test_full_snapshot(self) -> None:
        device = DeviceFields.model_validate(DEVICE_SNAPSHOT)
        assert device.assistant == ["recAST001"]
        assert device.available_assistants == ["recAST001", "recAST002"]
        assert device.pipeline == ["recPIPE01"]
        assert device.organization == ["recORG001"]
        assert device.identifier == "dev-kitchen-001"
        assert device.model == "Unitree G1"

    def test_minimal_snapshot(self) -> None:
        device = DeviceFields.model_validate({"Pipeline": ["recPIPE01"]})
        assert device.pipeline == ["recPIPE01"]
        assert device.assistant == []
        assert device.organization == []


class TestPipelineFieldsSnapshot:
    def test_full_snapshot(self) -> None:
        pipeline = PipelineFields.model_validate(PIPELINE_SNAPSHOT)
        assert pipeline.name == "Default Pipeline"
        assert pipeline.speech_to_text == ["deepgram"]
        assert pipeline.text_to_speech == ["elevenlabs"]
        assert pipeline.realtime_transcription is True


class TestAssistantFieldsSnapshot:
    def test_full_snapshot(self) -> None:
        assistant = AssistantFields.model_validate(ASSISTANT_SNAPSHOT)
        assert assistant.name == "Luna"
        assert assistant.id == "recAST001"
        assert assistant.voice == ["recVOICE01"]
        assert assistant.pipeline == ["recPIPE01"]
        assert assistant.faces == ["recFACE01", "recFACE02"]
        assert "location=kitchen" in assistant.variables
        assert assistant.keywords == "Luna kitchen"

    def test_minimal_snapshot(self) -> None:
        assistant = AssistantFields.model_validate({"Name": "Test", "Voice": ["v1"], "Pipeline": ["p1"]})
        assert assistant.name == "Test"
        assert assistant.faces == []
        assert assistant.variables == ""


class TestVoiceFieldsSnapshot:
    def test_full_snapshot(self) -> None:
        voice = VoiceFields.model_validate(VOICE_SNAPSHOT)
        assert voice.name == "Aria"
        assert voice.identifier == "aria-voice-id-123"
        assert voice.provider_name == ["ElevenLabs"]
        assert voice.gender == "Female"


class TestFaceFieldsSnapshot:
    def test_full_snapshot(self) -> None:
        face = FaceFields.model_validate(FACE_SNAPSHOT)
        assert face.name == "John Smith"
        assert face.external_image_id == "a1b2c3d4-e5f6-7890-abcd-ef1234567890"
        assert face.organization == ["recORG001"]
        assert face.description == "Head of Engineering"

    def test_minimal_snapshot(self) -> None:
        face = FaceFields.model_validate({})
        assert face.name == ""
        assert face.external_image_id == ""
        assert face.organization == []
        assert face.description == ""

    def test_face_without_description(self) -> None:
        face = FaceFields.model_validate(
            {"Name": "Jane Doe", "ExternalImageId": "uuid-123", "Organization": ["recORG001"]}
        )
        assert face.name == "Jane Doe"
        assert face.description == ""
