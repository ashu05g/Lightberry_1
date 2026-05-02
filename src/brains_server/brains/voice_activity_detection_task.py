import asyncio
import dataclasses

import numpy as np
import onnxruntime as ort

from brains_server.external_services.google_cloud_storage import download_gcs_file_to_cache
from brains_server.task_system.task import Publisher, Subscribe, Task, TaskConfig, dont_instrument
from brains_server.utils.data_types import PcmAudioSamples


@dataclasses.dataclass(frozen=True)
class VoiceActivityDetectionResult:
    """Silero voice activity result."""

    #: Speech probability returned by Silero.
    speech_probability: float
    #: Whether speech is present.
    is_speech: bool
    #: Timestamp of the edge between speech and non-speech if this message is an edge.
    is_edge_timestamp_s: float | None = None

    @property
    def is_speech_end_edge(self) -> bool:
        """Whether this message is an edge between speech and non-speech."""
        return self.is_edge_timestamp_s is not None and not self.is_speech

    @property
    def is_speech_start_edge(self) -> bool:
        """Whether this message is an edge between non-speech and speech."""
        return self.is_edge_timestamp_s is not None and self.is_speech


class VoiceActivityDetectionTaskConfig(TaskConfig):
    """Voice activity detection task configuration."""

    #: GCS URI of the merged Silero VAD model.
    model_uri: str = "gs://lightberry-models/silero/vad.onnx"
    #: Sample-rate hint consumed by the underlying Silero VAD core.
    silero_sample_rate_hz: int = 16_000
    #: Incoming PCM sample rate in Hertz.
    input_audio_sampling_rate_hz: int = 48_000
    #: Silero frame size at `silero_sample_rate_hz`.
    silero_frame_size_samples: int = 512
    #: Silero left-context size at `silero_sample_rate_hz`.
    silero_context_size_samples: int = 64
    #: Probability threshold to classify speech.
    speech_probability_threshold: float = 0.5


@dataclasses.dataclass
class VoiceActivityDetectionTaskState:
    """Voice activity detection runtime state."""

    #: Current recurrent state.
    recurrent_state: np.ndarray | None = None
    #: Buffered audio.
    buffered_audio: np.ndarray = dataclasses.field(default_factory=lambda: np.empty(0, dtype=np.int16))
    #: Rolling context in input-rate PCM samples.
    raw_context: np.ndarray = dataclasses.field(default_factory=lambda: np.empty(0, dtype=np.int16))
    #: Whether the previous frame was speech.
    previous_frame_was_speech: bool = False


class VoiceActivityDetectionTask(Task):
    """Run Silero VAD on incoming audio."""

    config: VoiceActivityDetectionTaskConfig
    state: VoiceActivityDetectionTaskState

    async def on_start(self) -> None:
        model_path = await download_gcs_file_to_cache(self.config.model_uri, self.tracer)
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

        assert self.session is not None
        session_inputs = self.session.get_inputs()
        session_outputs = self.session.get_outputs()

        self.audio_input_name = next(
            model_input.name
            for model_input in session_inputs
            if "state" not in model_input.name.lower() and "sr" not in model_input.name.lower()
        )
        self.state_input_name = next(
            model_input.name for model_input in session_inputs if "state" in model_input.name.lower()
        )
        self.probability_output_name = next(
            model_output.name for model_output in session_outputs if "state" not in model_output.name.lower()
        )
        self.state_output_name = next(
            model_output.name for model_output in session_outputs if "state" in model_output.name.lower()
        )

        state_shape = next(
            model_input.shape for model_input in session_inputs if model_input.name == self.state_input_name
        )
        normalized_state_shape = [dim if isinstance(dim, int) else 1 for dim in state_shape]
        self.state.recurrent_state = np.zeros(normalized_state_shape, dtype=np.float32)

        samples_per_silero_sample = self.config.input_audio_sampling_rate_hz / self.config.silero_sample_rate_hz
        if not samples_per_silero_sample.is_integer():
            raise ValueError(
                "Input audio sampling rate must be an integer multiple of Silero sample rate. "
                f"Got {self.config.input_audio_sampling_rate_hz} and {self.config.silero_sample_rate_hz}."
            )
        self.samples_per_silero_sample = int(samples_per_silero_sample)
        self.input_frame_size_samples = self.config.silero_frame_size_samples * self.samples_per_silero_sample
        self.input_context_size_samples = self.config.silero_context_size_samples * self.samples_per_silero_sample
        self.state.raw_context = np.zeros(self.input_context_size_samples, dtype=np.int16)

    async def _run_session_async(self, model_inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        """Run ONNX inference asynchronously off the event loop thread."""
        loop = asyncio.get_running_loop()
        inference_future: asyncio.Future[list[np.ndarray]] = loop.create_future()

        def inference_callback(results: list[np.ndarray], _user_data: object, error_message: str) -> None:
            if error_message:
                loop.call_soon_threadsafe(
                    inference_future.set_exception,
                    RuntimeError(f"ONNX Runtime async inference failed: {error_message}"),
                )
                return
            loop.call_soon_threadsafe(inference_future.set_result, results)

        self.session.run_async(
            [self.probability_output_name, self.state_output_name],
            model_inputs,
            inference_callback,
            None,
        )
        return await inference_future

    async def _run_model(
        self, raw_frame: np.ndarray, voice_activity_result: Publisher[VoiceActivityDetectionResult]
    ) -> None:
        if self.session is None or self.state.recurrent_state is None:
            raise RuntimeError("Silero VAD session must be initialized before inference.")

        frame_with_context = np.concatenate((self.state.raw_context, raw_frame))
        model_inputs = {
            self.audio_input_name: np.expand_dims(frame_with_context, axis=0),
            self.state_input_name: self.state.recurrent_state,
        }
        model_outputs = await self._run_session_async(model_inputs)

        probability_tensor = np.asarray(model_outputs[0], dtype=np.float32)
        probability = float(probability_tensor.reshape(-1)[0])
        self.state.recurrent_state = np.asarray(model_outputs[1], dtype=np.float32)
        self.state.raw_context = raw_frame[-self.input_context_size_samples :]

        is_speech = probability >= self.config.speech_probability_threshold

        message = VoiceActivityDetectionResult(
            speech_probability=probability,
            is_speech=is_speech,
            is_edge_timestamp_s=asyncio.get_running_loop().time()
            if self.state.previous_frame_was_speech != is_speech
            else None,
        )

        self.state.previous_frame_was_speech = is_speech
        await voice_activity_result.publish(message)

    @dont_instrument
    async def detect_voice_activity(
        self,
        input_audio_chunk: Subscribe[PcmAudioSamples],
        voice_activity_result: Publisher[VoiceActivityDetectionResult],
    ) -> None:
        """Detect voice activity in incoming PCM audio."""
        if input_audio_chunk.size == 0:
            return

        self.state.buffered_audio = np.concatenate((self.state.buffered_audio, input_audio_chunk.astype(np.int16)))
        while self.state.buffered_audio.shape[0] >= self.input_frame_size_samples:
            frame = self.state.buffered_audio[: self.input_frame_size_samples]
            self.state.buffered_audio = self.state.buffered_audio[self.input_frame_size_samples :]
            await self._run_model(frame, voice_activity_result)
