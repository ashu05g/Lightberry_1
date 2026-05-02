import asyncio
import dataclasses
import enum
from datetime import timedelta

from opentelemetry import trace

from brains_server.brains.message_types import (
    ActionRequest,
    AudioChunkMessage,
    HasTranscriptMetadata,
    ResponseAction,
    TranscriptMetadata,
    VerbalResponseDoneMessage,
)
from brains_server.brains.shared_context import RobotSpeakingWindows, Slog
from brains_server.brains.verbal_response_decider import ResponseDecisionMessage
from brains_server.task_system.task import Publisher, Subscribe, Task, TaskConfig, Timer, dont_instrument
from brains_server.utils.data_types import PcmAudioSamples


@dataclasses.dataclass
class AudioBufferReadResult:
    """Result of reading a chunk from the audio buffer."""

    #: The chunk if one is available, otherwise `None` if more chunks may be available later.
    chunk: AudioChunkMessage | None
    #: Whether the stream is finished.
    is_complete: bool


@dataclasses.dataclass
class AudioBuffer:
    """Specialized buffer of audio chunks for accumulating audio to potentially emit based on the state.

    This buffer accumulates audio from the first sentence and the rest of the audio separately.
    """

    #: The buffer for the first sentence.
    first_sentence_buffer: list[AudioChunkMessage] = dataclasses.field(default_factory=list)
    #: The buffer for the rest of the audio.
    rest_buffer: list[AudioChunkMessage] = dataclasses.field(default_factory=list)
    #: Whether the `first_sentence_buffer` is complete.
    first_sentence_buffer_is_complete: bool = False
    #: Whether the `rest_buffer` is complete.
    rest_buffer_is_complete: bool = False
    #: Whether the buffer is done.
    is_read_to_end: bool = False

    #: The offset of the next chunk to read.
    _read_offset: int = 0
    #: Whether to read from the first sentence buffer.
    _read_from_first_sentence_buffer: bool = True

    def add_chunk(self, chunk: AudioChunkMessage) -> None:
        """Add a chunk to the buffer."""
        if chunk.metadata.is_first_sentence:
            if chunk.is_final_chunk:
                self.first_sentence_buffer_is_complete = True
                self.first_sentence_buffer.append(
                    dataclasses.replace(chunk, is_final_chunk=False, text=chunk.text + " ")
                )
            else:
                self.first_sentence_buffer.append(chunk)
        else:
            self.rest_buffer.append(chunk)
            if chunk.is_final_chunk:
                self.rest_buffer_is_complete = True

    def read_chunk(self) -> AudioBufferReadResult:
        """Read chunks from the buffer.

        Caller needs to check whether `is_final_chunk` is `True` to determine if the stream is complete.

        Raises:
            RuntimeError: If the buffers are both complete.

        Returns:
            A result containing a chunk if one is available, otherwise `None` if more chunks may be available later,
        """
        # First we attempt to read from the first sentence buffer.
        if self._read_from_first_sentence_buffer:
            if len(self.first_sentence_buffer) > self._read_offset:
                chunk = self.first_sentence_buffer[self._read_offset]
                self._read_offset += 1
                return AudioBufferReadResult(chunk=chunk, is_complete=False)
            # If the first sentence buffer is complete, switch to the rest buffer
            if self.first_sentence_buffer_is_complete:
                self._read_from_first_sentence_buffer = False
                self._read_offset = 0
                return self.read_chunk()
            return AudioBufferReadResult(None, False)  # Tell the caller to try again later

        if len(self.rest_buffer) > self._read_offset:
            chunk = self.rest_buffer[self._read_offset]
            self._read_offset += 1
            self.is_read_to_end = chunk.is_final_chunk
            return AudioBufferReadResult(chunk, chunk.is_final_chunk)
        self.is_read_to_end = self.rest_buffer_is_complete
        return AudioBufferReadResult(None, self.rest_buffer_is_complete)


class GateState(enum.IntEnum):
    """Gate action for response gating decisions."""

    #: We have not yet received a response decision.
    UNKNOWN = 0
    #: We should respond to the user.
    OPEN = 1
    #: We should ignore the current action.
    CLOSED = 2


@dataclasses.dataclass
class GatingData:
    """Data for gating output."""

    #: The span used for tracking the gate lifecycle.
    span: trace.Span
    #: The transcript metadata of the current response decision.
    metadata: TranscriptMetadata
    #: Current age (in seconds) of the gate.
    age_s: float = 0.0
    #: The current state of the output gate.
    #: This is `None` until we receive a response decision.
    gate_state: GateState = dataclasses.field(default=GateState.UNKNOWN)
    #: The audio buffer.
    audio_buffer: AudioBuffer = dataclasses.field(default_factory=AudioBuffer)
    #: The requested physical action.
    verbal_response_done: VerbalResponseDoneMessage | None = dataclasses.field(default=None)
    #: The estimated amount of audio buffered to the client from this gate in seconds.
    #: This is used when the gate is open.
    estimated_audio_buffered_s: float = 0.0
    #: Whether the metadata and action request have been published.
    verbal_response_done_published: bool = False
    #: The response decision originally proposed for this gate.
    proposed_response_decision: ResponseDecisionMessage | None = None
    #: Whether consumption feedback has been published.
    response_decision_feedback_published: bool = False

    def set_verbal_response_done(self, verbal_response_done: VerbalResponseDoneMessage) -> None:
        """Set the verbal response done message.

        This stores the verbal response done message and communicates to the audio buffer whether it has a multiple
        audio chunks to handle.
        """
        self.verbal_response_done = verbal_response_done
        self.verbal_response_done_published = False
        # If the verbal response done message indicates that there is only one sentence, then we can mark the rest buffer as complete.
        if not verbal_response_done.has_multiple_sentences:
            self.audio_buffer.rest_buffer_is_complete = True


class OutputGateConfig(TaskConfig):
    """Configuration for the audio output gate."""

    #: The time interval for draining audio and actions from the selected gate.
    drain_audio_and_actions_tick: timedelta = timedelta(milliseconds=5)
    #: Amount of audio to buffer in seconds.
    audio_buffer_amount_s: float = 0.5


@dataclasses.dataclass
class OutputGateTaskState:
    """Runtime state for the audio output gate."""

    #: Response decisions keyed by transcript correlation key.
    gate_data: dict[float, GatingData] = dataclasses.field(default_factory=dict)
    #: The gate that is currently selected to act on.
    selected_gate: GatingData | None = dataclasses.field(default=None)


class OutputGateTask(Task):
    """Gate task that controls what outputs are used and when.

    Data flows from other tasks to the output gate, the output gate then decides what outputs to pass through and emits
    feedback back to tasks that generated the output.
    """

    slog_channel = "output_gate"

    config: OutputGateConfig
    state: OutputGateTaskState

    async def on_response_decision(
        self,
        response_decision: Subscribe[ResponseDecisionMessage],
    ) -> None:
        """Store response decisions and select the appropriate gate to act on."""
        gate_to_update = self._get_gating_data(response_decision)
        gate_to_update.proposed_response_decision = response_decision
        match response_decision.action, self.state.selected_gate:
            case (ResponseAction.RESPOND, None):
                self._open_gate(gate_to_update)
            case (
                ResponseAction.RESPOND,
                GatingData(metadata=current_gate_metadata) as current_gate,
            ) if response_decision.metadata.is_newer_than(current_gate_metadata):
                current_gate.span.add_event("Gate closed due to newer metadata")
                self._close_gate()
                self._open_gate(gate_to_update)
            case ResponseAction.BEING_INTERRUPTED, None:
                pass
            case ResponseAction.BEING_INTERRUPTED, GatingData() as current_gate:
                current_gate.span.add_event("Interruption")
                self._close_gate()  # For interrupts we simply cancel any existing gate

    def _cancel_gate(self, gate: GatingData) -> None:
        """Cancel the gate.

        This can be used whether or not a gate has been opened.
        """
        if gate.gate_state is GateState.OPEN:
            RobotSpeakingWindows.get().close(asyncio.get_running_loop().time() + gate.estimated_audio_buffered_s)
        if gate.gate_state is GateState.CLOSED:
            self.logger.warning("Gate is already closed")
            return
        gate.gate_state = GateState.CLOSED
        gate.span.end()

    def _close_gate(self) -> None:
        """Close the selected gate."""
        if self.state.selected_gate is None:
            RobotSpeakingWindows.get().close(asyncio.get_running_loop().time())
            raise RuntimeError("No gate available to close")
        self._cancel_gate(self.state.selected_gate)
        self.state.selected_gate = None

    def _open_gate(self, gate_to_open: GatingData) -> None:
        """Select the gate to open."""
        if self.state.selected_gate is not None:
            self._close_gate()

        self.state.selected_gate = gate_to_open
        self.state.selected_gate.gate_state = GateState.OPEN
        self.state.selected_gate.span.add_event("Gate opened")
        RobotSpeakingWindows.get().open(asyncio.get_running_loop().time())

        # Garbage collect old gates.
        gates_to_cancel = [
            (key, maybe_old_gate)
            for key, maybe_old_gate in self.state.gate_data.items()
            if maybe_old_gate.gate_state is not GateState.OPEN and maybe_old_gate.age_s >= 60.0
        ]
        for key, gate_to_delete in gates_to_cancel:
            self._cancel_gate(gate_to_delete)
            del self.state.gate_data[key]

    @dont_instrument
    async def drain_audio_and_actions(
        self,
        drain_audio_and_actions_tick: Timer,
        selected_audio: Publisher[PcmAudioSamples],
        selected_action: Publisher[ActionRequest],
        accepted_output: Publisher[VerbalResponseDoneMessage],
        new_character_id: Publisher[str],
        consumed_response_decision: Publisher[ResponseDecisionMessage],
    ) -> None:
        """Timer event to drain audio and actions from the selected gate."""
        current_gate = self.state.selected_gate
        if not current_gate:
            return

        with trace.use_span(current_gate.span, end_on_exit=False) as span:
            # Publish the requested action when it becomes available
            if current_gate.verbal_response_done and not current_gate.verbal_response_done_published:
                span.add_event("Verbal response done")
                if current_gate.verbal_response_done.action_request:
                    asyncio.create_task(selected_action.publish(current_gate.verbal_response_done.action_request))
                if current_gate.verbal_response_done.new_character_id is not None:
                    asyncio.create_task(new_character_id.publish(current_gate.verbal_response_done.new_character_id))
                asyncio.create_task(accepted_output.publish(current_gate.verbal_response_done))
                asyncio.create_task(
                    self._publish_consumption_feedback(
                        current_gate,
                        publisher=consumed_response_decision,
                    )
                )
                Slog.event("llm", current_gate.verbal_response_done.verbal_response)
                current_gate.verbal_response_done_published = True

            current_gate.estimated_audio_buffered_s = max(
                current_gate.estimated_audio_buffered_s - drain_audio_and_actions_tick.total_seconds(), 0.0
            )
            if current_gate.estimated_audio_buffered_s < self.config.audio_buffer_amount_s:
                # Try to read a chunk from the audio buffer
                read_result = current_gate.audio_buffer.read_chunk()
                if read_result.chunk:
                    current_gate.estimated_audio_buffered_s += read_result.chunk.duration_s
                    await selected_audio.publish(read_result.chunk.audio_data)
                    if read_result.chunk.text:
                        RobotSpeakingWindows.get().append_text(
                            read_result.chunk.text, asyncio.get_running_loop().time()
                        )
                if read_result.is_complete:
                    span.add_event("Finished reading audio buffer")

            # When the audio buffer is complete and the verbal response done message has been published, close the gate.
            # It is important that both of these things happen before closing the gate otherwise actions or audio get lost.
            if current_gate.audio_buffer.is_read_to_end and current_gate.verbal_response_done_published:
                span.add_event("Gate closed due to final audio chunk")
                self._close_gate()

    @dont_instrument
    async def store_audio(self, audio_chunk: Subscribe[AudioChunkMessage]) -> None:
        """Store an audio request with the associated gating data."""
        self._get_gating_data(audio_chunk).audio_buffer.add_chunk(audio_chunk)

    async def store_verbal_response_done(
        self,
        verbal_response_done: Subscribe[VerbalResponseDoneMessage],
    ) -> None:
        """Store an action request with the associated gating data."""
        gate = self._get_gating_data(verbal_response_done)
        gate.set_verbal_response_done(verbal_response_done)

    async def _publish_consumption_feedback(
        self,
        gate: GatingData,
        publisher: Publisher[ResponseDecisionMessage],
    ) -> None:
        """Publish feedback that a proposed response decision was consumed."""
        if gate.response_decision_feedback_published or gate.proposed_response_decision is None:
            return
        await publisher.publish(gate.proposed_response_decision)
        gate.response_decision_feedback_published = True

    def _get_gating_data(self, datum: HasTranscriptMetadata) -> GatingData:
        """Get the gating data for a correlation key.

        Args:
            datum: A piece of data that has transcript metadata that can be used to look up gating data.

        Returns:
            The gating data for the datum.
        """
        if gate_data := self.state.gate_data.get(datum.metadata.correlation_key):
            return gate_data
        gate_data = GatingData(metadata=datum.metadata, span=self.tracer.start_span("Gate"))
        self.state.gate_data[datum.metadata.correlation_key] = gate_data
        return gate_data
