import argparse
import asyncio
from pathlib import Path
from typing import Any, Final

from brains_server.brains.detection_enrichment_task import DetectionEnrichmentTask
from brains_server.brains.gaze_engagement_task import GazeEngagementTask, GazeEngagementTaskConfig
from brains_server.brains.image_detection_aligner import ImageDetectionAlignerTask
from brains_server.brains.motor_cortex_task import MotorCortexTask, MotorCortexTaskConfig
from brains_server.brains.output_gate import OutputGateTask
from brains_server.brains.person_recognition import PersonRecognitionTask, PersonRecognitionTaskConfig
from brains_server.brains.pipeline_configuration import PipelineConfiguration
from brains_server.brains.robot_health_task import AudioHealthMetrics, HealthTaskConfig, RobotHealthTask
from brains_server.brains.robot_message_splitter_task import RobotMessageSplitterTask
from brains_server.brains.scene_state_task import SceneStateTask, SceneStateTaskConfig
from brains_server.brains.shared_context import (
    Characters,
    RegisteredFaceIds,
    RobotSpeakingWindows,
    SessionId,
    Slog,
    VisualSceneSummaryCache,
)
from brains_server.brains.speech_to_text.transcription_task import (
    DeepgramTranscriptionConfig,
    TranscriptionTask,
    TranscriptionTaskConfig,
)
from brains_server.brains.text_to_speech import (
    ElevenLabsGenerationConfig,
    TextToSpeechTask,
    TextToSpeechTaskConfig,
)
from brains_server.brains.verbal_response import AUDIO_TAGS_PROMPT, VerbalResponseTask, VerbalResponseTaskConfig
from brains_server.brains.verbal_response_decider import VerbalResponseDeciderBrain, VerbalResponseDeciderBrainConfig
from brains_server.brains.visual_summary_generator import VisualSummaryGenerator, VisualSummaryGeneratorConfig
from brains_server.brains.voice_activity_detection_task import VoiceActivityDetectionTask
from brains_server.external_services.airtable import AirtableClient
from brains_server.external_services.aws import AwsConfig
from brains_server.external_services.exa import ExaConfig
from brains_server.external_services.face_registration import FaceRegistrationConfig
from brains_server.external_services.openai import OpenAiConfig
from brains_server.logging.session_logger import SessionLogger
from brains_server.platforms.gcp import GcpSecretAccessor
from brains_server.task_system.system import SystemBuilder, SystemRunner
from brains_server.task_system.utility_types import NamedCallable
from brains_server.task_system.visualization import generate_dot_digraph, generate_mermaid_flowchart
from brains_server.utils.data_types import PcmAudioSamples
from brains_server.utils.speech_segments import SpeechSegments
from lightberry.v1 import cloud_interface_pb2

__all__ = ["create_thinking_agent"]

AUDIO_SAMPLING_RATE_HZ: Final = 48_000
DEFAULT_SMALL_MODEL = "openai/gpt-oss-120b"
DEFAULT_LARGE_MODEL = "gpt-5.4-mini"

system_builder = SystemBuilder()
audio_input = system_builder.input("audio_input")
image_input = system_builder.input("image_input")
message_from_robot = system_builder.input("message_from_robot")
message_to_robot = system_builder.output("message_to_robot")
audio_output = system_builder.output("audio_output")

# Declare the tasks in our system
robot_health_task = system_builder.add_task("robot_health", RobotHealthTask)
robot_message_splitter = system_builder.add_task("robot_message_splitter", RobotMessageSplitterTask)
detection_enrichment = system_builder.add_task("detection_enrichment", DetectionEnrichmentTask)
gaze_engagement = system_builder.add_task("gaze_engagement", GazeEngagementTask)
transcription = system_builder.add_task("transcription", TranscriptionTask)
image_detection_aligner = system_builder.add_task("image_detection_aligner", ImageDetectionAlignerTask)
verbal_response_decider = system_builder.add_task("verbal_response_decider", VerbalResponseDeciderBrain)
verbal_response = system_builder.add_task("verbal_response", VerbalResponseTask)
text_to_speech = system_builder.add_task("text_to_speech", TextToSpeechTask)
output_gate = system_builder.add_task("output_gate", OutputGateTask)
motor_cortex = system_builder.add_task("motor_cortex", MotorCortexTask)
scene_state = system_builder.add_task("scene_state", SceneStateTask)
person_recognition = system_builder.add_task("person_recognition", PersonRecognitionTask)
visual_summary_generator = system_builder.add_task("visual_summary_generator", VisualSummaryGenerator)
voice_activity_detection = system_builder.add_task("voice_activity_detection", VoiceActivityDetectionTask)


# Wire up the channels
## IO inputs
audio_input.send_to(robot_health_task.input_audio_chunk)
audio_input.send_to(transcription.input_audio_chunk)
audio_input.send_to(voice_activity_detection.input_audio_chunk)
image_input.send_to(image_detection_aligner.image)
image_input.send_to(robot_health_task.image)
image_input.send_to(verbal_response.latest_image)
image_input.send_to(visual_summary_generator.latest_image)

message_from_robot.send_to(robot_message_splitter.message_from_robot)

robot_message_splitter.robot_status.send_to(robot_health_task.robot_status)
robot_message_splitter.scene_description.send_to(detection_enrichment.scene_description)
robot_message_splitter.robot_status.send_to(scene_state.robot_status)
robot_message_splitter.tool_invocation_response.send_to(motor_cortex.tool_invocation_response)
detection_enrichment.enriched_scene_description.send_to(image_detection_aligner.enriched_scene_description)
detection_enrichment.enriched_scene_description.send_to(scene_state.enriched_scene_description)
detection_enrichment.enriched_scene_description.send_to(gaze_engagement.enriched_scene_description)

image_detection_aligner.output.send_to(person_recognition.aligned)
image_detection_aligner.output.send_to(verbal_response.latest_aligned)
person_recognition.track_identities.send_to(verbal_response.latest_track_identities)

## Task connections
transcription.transcripts.send_to(verbal_response_decider.verbal_input)
transcription.transcripts.send_to(visual_summary_generator.verbal_input)
gaze_engagement.gaze_engagement.send_to(verbal_response_decider.gaze_engagement)

motor_cortex.tool_invocation.send_to(message_to_robot)
person_recognition.message_to_robot.send_to(message_to_robot)
transcription.transcripts.send_to(verbal_response.verbal_input)
verbal_response_decider.response_decided.send_to(output_gate.response_decision)
output_gate.consumed_response_decision.send_to(verbal_response_decider.response_decision_feedback)
verbal_response.response.send_to(text_to_speech.input_text_chunk)
verbal_response.verbal_response_done.send_to(output_gate.verbal_response_done)
output_gate.new_character_id.send_to(transcription.new_character_id)
output_gate.new_character_id.send_to(verbal_response_decider.new_character_id)
text_to_speech.output_audio_chunk.send_to(output_gate.audio_chunk)
output_gate.selected_action.send_to(motor_cortex.requested_action)
output_gate.selected_audio.send_to(audio_output)
output_gate.accepted_output.send_to(verbal_response.accepted_output)
output_gate.accepted_output.send_to(verbal_response_decider.last_accepted_output)
scene_state.scene_delta.send_to(verbal_response.scene_state)
person_recognition.track_identities.send_to(scene_state.track_identities)

# Validate that all input channels are connected
# This way we don't have tasks sitting around waiting for input that never comes
if unconnected_channels := system_builder.find_unconnected_input_channels():
    raise ValueError(f"Unconnected input channels: {unconnected_channels}")


async def create_thinking_agent(
    pipeline_configuration: PipelineConfiguration,
    session_id: str,
    on_audio_output: NamedCallable[[PcmAudioSamples], None],
    on_message_to_robot: NamedCallable[[cloud_interface_pb2.CloudToRobotData], None],
    on_audio_health: NamedCallable[[AudioHealthMetrics], None] | None = None,
    sample_rate_hz: int = AUDIO_SAMPLING_RATE_HZ,
    io_loop: asyncio.AbstractEventLoop | None = None,
    session_logger: SessionLogger | None = None,
    airtable_client: AirtableClient | None = None,
) -> SystemRunner:
    """Create an instance of the thinking agent system with the given configuration."""
    large_model = pipeline_configuration.large_model or DEFAULT_LARGE_MODEL
    small_model = pipeline_configuration.small_model or DEFAULT_SMALL_MODEL

    outputs: dict[str, NamedCallable[[Any], None]] = {
        "audio_output": on_audio_output,
        "message_to_robot": on_message_to_robot,
    }
    if on_audio_health is not None:
        outputs["audio_health"] = on_audio_health

    (
        groq_config,
        openai_config,
        aws_config,
        deepgram_api_key,
        eleven_labs_api_key,
        moondream_api_key,
    ) = await asyncio.gather(
        OpenAiConfig.groq(),
        OpenAiConfig.openai(),
        AwsConfig.create(),
        GcpSecretAccessor.get_secret("deepgram-api-key", "DEEPGRAM_API_KEY"),
        GcpSecretAccessor.get_secret("elevenlabs-api-key", "ELEVENLABS_API_KEY"),
        GcpSecretAccessor.get_secret("moondream-api-key", "MOONDREAM_API_KEY"),
    )
    exa_config = await ExaConfig.create()

    default_character = pipeline_configuration.personalities.get(pipeline_configuration.default_character_id)
    if default_character is None:
        raise ValueError(
            f"Default character ID {pipeline_configuration.default_character_id} not found in personalities"
        )

    if airtable_client is None:
        airtable_client = await AirtableClient.from_environment()

    face_registration_config = FaceRegistrationConfig(
        aws_config=aws_config,
        rekognition_collection_id="lightberry_faces",
        organization_id=pipeline_configuration.organization_id,
        character_id=pipeline_configuration.default_character_id,
    )

    # Always instruct the LLM to generate audio tags — they're used for robot
    # motions even when the TTS model strips them before synthesis.
    for character in pipeline_configuration.personalities.values():
        character.system_prompt = f"{character.system_prompt}\n\n{AUDIO_TAGS_PROMPT}"

    return system_builder.build(
        {
            "robot_health": HealthTaskConfig(input_audio_sampling_rate_hz=sample_rate_hz),
            "transcription": TranscriptionTaskConfig(
                backend=DeepgramTranscriptionConfig(
                    api_key=deepgram_api_key,
                ),
                input_audio_sampling_rate_hz=sample_rate_hz,
                character_id=pipeline_configuration.default_character_id,
                key_terms=default_character.stt_key_terms,
            ),
            "verbal_response_decider": VerbalResponseDeciderBrainConfig(
                llm_config=groq_config,
                model=small_model,
                output_audio_sampling_rate_hz=sample_rate_hz,
            ),
            "verbal_response": VerbalResponseTaskConfig(
                llm_config=openai_config,
                model=large_model,
                tool_descriptions=pipeline_configuration.tool_descriptions,
                face_registration_config=face_registration_config,
                exa_config=exa_config,
            ),
            "text_to_speech": TextToSpeechTaskConfig(
                backend=ElevenLabsGenerationConfig(api_key=eleven_labs_api_key),
                output_audio_sampling_rate_hz=sample_rate_hz,
            ),
            "motor_cortex": MotorCortexTaskConfig(
                tool_descriptions=pipeline_configuration.tool_descriptions,
                llm_config=groq_config,
                model="openai/gpt-oss-120b",
            ),
            "gaze_engagement": GazeEngagementTaskConfig(),
            "scene_state": SceneStateTaskConfig(),
            "person_recognition": PersonRecognitionTaskConfig(aws=aws_config),
            "visual_summary_generator": VisualSummaryGeneratorConfig(
                moondream_api_key=moondream_api_key,
            ),
        },
        outputs=outputs,
        context={
            SessionId: session_id,
            Characters: pipeline_configuration.personalities,
            RegisteredFaceIds: dict(pipeline_configuration.registered_face_ids),
            VisualSceneSummaryCache: {},
            RobotSpeakingWindows: SpeechSegments(max_segments=3),
            Slog: session_logger,
        },
        opentelemetry_attributes={"lightberry.session_id": session_id},
        io_loop=io_loop,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate the thinking agent graph artifacts.")
    parser.parse_args()

    mermaid_chart = generate_mermaid_flowchart(system_builder).rstrip()
    dot_graph = generate_dot_digraph(system_builder)
    generated_readme = f"# Agents\n\n## Thinking Agent\n\n```mermaid\n{mermaid_chart}\n```\n"

    directory = Path(__file__).parent
    directory.joinpath("README.md").write_text(generated_readme)
    directory.joinpath("thinking_agent.dot").write_text(dot_graph)
