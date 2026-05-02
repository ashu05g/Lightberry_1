import asyncio
import dataclasses
import enum
import json
from typing import Final, cast

from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion_message_param import ChatCompletionMessageParam
from pydantic import BaseModel, ConfigDict

from brains_server.brains.message_types import (
    GazeEngagementState,
    ResponseAction,
    Transcript,
    TranscriptMetadata,
    VerbalResponseDoneMessage,
)
from brains_server.brains.shared_context import Characters, RobotSpeakingWindows
from brains_server.external_services.openai import OpenAiConfig
from brains_server.task_system.task import Publisher, Subscribe, SubscribeOptional, Task, TaskConfig
from brains_server.utils.async_utilities import call_and_race_coroutines
from brains_server.utils.elevenlabs_audio_tags import strip_audio_tags
from brains_server.utils.text_cleaner import replace_unicode_characters


class InternalResponseAction(enum.StrEnum):
    """Internal response vocabulary for the verbal response decider."""

    WAIT = "wait"
    IGNORE = "ignore"


#: All possible response actions.
type AllResponseActions = ResponseAction | InternalResponseAction


class SpeakScoreOutput(BaseModel):
    """Structured output: brief reasoning plus an integer 0-9 score for how strongly to speak."""

    model_config = ConfigDict(extra="forbid")

    reasoning: str
    score: int


SPEAK_SCORE_RESPONSE_FORMAT: Final = {
    "type": "json_schema",
    "json_schema": {
        "name": "speak_score",
        "strict": True,
        "schema": SpeakScoreOutput.model_json_schema(),
    },
}


@dataclasses.dataclass
class ResponseDecision:
    """Parsed decision derived from the LLM score."""

    action: AllResponseActions
    score: int = 0
    reasoning: str = ""
    wait_s: float = 0.0


@dataclasses.dataclass
class ResponseDecisionMessage:
    """Response decision message with transcript metadata."""

    #: Transcript metadata.
    metadata: TranscriptMetadata
    #: The list of all transcripts used for the decision
    transcripts_used: list[Transcript]
    #: The decided action
    action: ResponseAction


CHATTER_WINDOW_S: Final = 30.0
MAX_CHATTER_ENTRIES: Final = 8
MAX_CONVERSATION_LOG_ENTRIES: Final = 50

DEFAULT_DECIDER_SYSTEM_PROMPT: Final = """\
You are the turn-taking brain inside a conversational robot called {robot_name}. Your job is to decide when {robot_name} should speak based on the conversation history and the last utterance transcribed.

The input you get is mostly a live audio transcript of what the robot hears. You don't know who the speakers are — it just says "Someone" when you hear someone else, and {robot_name} for when you speak. When available, you also get a one-line summary of nearby people and how many of them appear to be looking at {robot_name}.

# Context about {robot_name} and its personality
{robot_context}

# Your job

Given the recent conversation, the new utterance, and your personality, decide how strongly you believe {robot_name} should speak next. \
Return `score` as an integer 0-9 (0 = DEFINITELY you should NOT respond, 9 = DEFINITELY you should respond) and \
`reasoning` as one short sentence.

# How to score

## LOW (0-2) — stay silent

- It sounds like other people are having their own conversation — stay in LOW until someone clearly addresses {robot_name}
- Side chatter not directed at {robot_name}
- Someone else is being addressed ("what do you think, Alice?")
- {robot_name} just spoke and the reply doesn't expect a follow-up
- Background noise, stray fragments, misheard transcription

## MID (3-6) — probably wait, might speak

- The speaker sounds mid-thought: trailing off, "um…", "I was thinking maybe…", incomplete grammar
- A short affirmation ("yeah", "right", "okay") while a larger thought is still unfolding
- Unclear whether the remark was directed at {robot_name} or to someone else in the room
- Someone is narrating, thinking out loud, or processing something
- Lean 3-4 if pausing feels safer, 5-6 if replying feels natural

## HIGH (7-9) — speak now

- Someone finished a clear thought AND directed it at {robot_name} (a question, command, greeting, or said {robot_name}'s name)
- Natural back-and-forth is in progress and it's clearly {robot_name}'s turn
- A question was asked and the person asking is silent, expecting an answer

# Gaze signals

When a `Nearby people: N (with gaze data: M, looking at {robot_name}: K)` line is present, use it as soft evidence:

- People looking at {robot_name} is positive evidence that ambiguous speech may be directed at {robot_name} — nudge toward HIGH.
- If nobody nearby appears to be looking at {robot_name}, don't respond to vague verbal cues — nudge toward LOW.
- `with gaze data: M` is the number of people for whom gaze could actually be estimated; the rest are "unknown", NOT "not looking". If `M` is 0 or much smaller than `N`, treat the looking count as unreliable and rely on the verbal cues instead.
- If the gaze line is absent entirely, gaze data is unavailable — ignore this signal and decide from the conversation alone.

# Tie-breakers

- Use the context of the conversation to decide if the person is addressing {robot_name} or someone else.
- Rely on the context to adjust whether to talk more or less
- If the thought or sentence doesn't feel complete, it isn't — pick MID.
- Not every utterance expects a spoken response. Humans narrate, pause, and think aloud — that's usually MID, not HIGH.
- If the recent conversation shows {robot_name} was just corrected for speaking ("I wasn't talking to you", "be quiet", "shh", "hold on"), stay noticeably more cautious for the next few turns — lean toward LOW until someone clearly re-engages {robot_name} by name or with a direct question.
"""


class VerbalResponseDeciderBrainConfig(TaskConfig):
    """Verbal response decider configuration."""

    #: Configuration for the LLM provider
    llm_config: OpenAiConfig
    #: The model to use
    model: str
    #: Sampling rate of generated audio.
    output_audio_sampling_rate_hz: int
    #: How many queries to issue in parallel.
    multi_fire_query_count: int = 2
    #: Score (0-9) strictly below which speech is ignored.
    lower_threshold: int = 3
    #: Score (0-9) strictly above which the robot responds.
    upper_threshold: int = 6
    #: Minimum wait duration in seconds (at the upper edge of the dead zone).
    wait_min_s: float = 1.0
    #: Maximum wait duration in seconds (at the lower edge of the dead zone).
    wait_max_s: float = 3.0
    #: Minimum seconds the robot must have been speaking during a transcript window for it to
    #: count as an interruption. Filters out tail-end overlaps where the robot was just
    #: finishing as the user started talking.
    min_overlap_for_interruption_s: float = 1.0


@dataclasses.dataclass
class VerbalResponseDeciderState:
    """Verbal response decider state."""

    #: Buffer of transcripts to be processed.
    transcript_buffer: list[Transcript] = dataclasses.field(default_factory=list)
    #: Buffer of transcripts the robot ignored.
    ignored_chatter: list[Transcript] = dataclasses.field(default_factory=list)
    #: Chronological conversation log: (monotonic_time, speaker, text).
    conversation_log: list[tuple[float, str, str]] = dataclasses.field(default_factory=list)


class VerbalResponseDeciderBrain(Task):
    """Turn-taking decider for a conversational robot.

    Asks the LLM for an integer score 0-9 + brief reasoning, and maps the score to
    RESPOND/WAIT/IGNORE via configurable thresholds. When audio is playing and the score
    crosses the upper threshold, the action becomes BEING_INTERRUPTED instead of RESPOND.
    """

    slog_channel = "vad"

    config: VerbalResponseDeciderBrainConfig
    state: VerbalResponseDeciderState

    async def on_start(self) -> None:
        """Set up the OpenAI client and telemetry."""
        self._telemetry_attributes = self.config.llm_config.make_open_telemetry_attributes(self.config.model)
        self._token_counter = self.config.llm_config.make_token_counter(
            self.meter, self.config.model, task_name=self.__class__.__name__
        )
        self._openai_client = self.config.llm_config.make_client()
        self._process_transcript_latency = self.meter.create_histogram(
            name="verbal_response_decider.process_transcript.latency",
            description="Latency of processing a transcript for response decision",
            unit="ms",
            explicit_bucket_boundaries_advisory=[i * 50 for i in range(1, 40)] + [2_000, 3_000, 4_000, 5_000],
        )
        self._pending_retry_task: asyncio.Task[None] | None = None

    async def on_stop(self) -> None:
        """Clean up the OpenAI client."""
        self._cancel_pending_retry()
        await self._openai_client.close()

    def _cancel_pending_retry(self) -> None:
        """Cancel any in-flight `_wait_and_retry` task so its publish can't supersede a newer transcript."""
        if self._pending_retry_task is not None and not self._pending_retry_task.done():
            self._pending_retry_task.cancel()
        self._pending_retry_task = None

    def _spawn_retry(
        self,
        accumulated_text: str,
        robot_name: str,
        verbal_input: Transcript,
        transcripts_used: list[Transcript],
        decision: ResponseDecision,
        gaze_engagement: GazeEngagementState | None,
        response_decided: Publisher[ResponseDecisionMessage],
    ) -> None:
        """Spawn `_wait_and_retry` as a tracked background task that a newer transcript can cancel."""
        self._pending_retry_task = asyncio.create_task(
            self._wait_and_retry(
                accumulated_text,
                robot_name,
                verbal_input,
                transcripts_used,
                decision,
                gaze_engagement,
                response_decided,
            ),
            name=f"verbal_response_decider._wait_and_retry({verbal_input.metadata.correlation_key})",
        )

    async def on_character_change(self, new_character_id: Subscribe[str]) -> None:
        """Handle a robot character change event."""
        self.state.ignored_chatter = []
        self.state.conversation_log = []
        self._log_entry(Characters.get_character(new_character_id).name, "(just booted up)")

    async def handle_gate_feedback(self, response_decision_feedback: Subscribe[ResponseDecisionMessage]) -> None:
        """Track whether a previously proposed decision was consumed by output gating."""
        self.state.transcript_buffer = [
            transcript
            for transcript in self.state.transcript_buffer
            if transcript not in response_decision_feedback.transcripts_used
        ]

    def _move_old_transcripts_to_ignored_chatter(self, latest_transcript: Transcript) -> None:
        """Move old transcripts to the ignored chatter buffer."""
        start_time_s = latest_transcript.metadata.transcript_start_time_s
        transcripts_to_expire = [
            transcript
            for transcript in self.state.transcript_buffer
            if transcript.metadata.transcript_start_time_s < start_time_s - CHATTER_WINDOW_S
        ]
        self.state.transcript_buffer = [
            transcript
            for transcript in self.state.transcript_buffer
            if transcript.metadata.transcript_start_time_s >= start_time_s - CHATTER_WINDOW_S
        ]
        self.state.ignored_chatter += transcripts_to_expire
        self.state.ignored_chatter = self.state.ignored_chatter[-MAX_CHATTER_ENTRIES:]

    def _log_entry(self, speaker: str, text: str) -> None:
        self.state.conversation_log.append((asyncio.get_running_loop().time(), speaker, text))
        if len(self.state.conversation_log) > MAX_CONVERSATION_LOG_ENTRIES:
            self.state.conversation_log = self.state.conversation_log[-MAX_CONVERSATION_LOG_ENTRIES:]

    async def record_accepted_output(self, last_accepted_output: Subscribe[VerbalResponseDoneMessage]) -> None:
        """Append a robot response to the conversation log when the output gate accepts it."""
        response_text = strip_audio_tags(replace_unicode_characters(last_accepted_output.verbal_response))
        character_name = Characters.get_character(last_accepted_output.metadata.character_id).name
        self._log_entry(character_name, response_text)

    def _build_system_prompt(self, character_id: str) -> str:
        """Build the current system prompt from the active character."""
        character = Characters.get_character(character_id)
        system_prompt = DEFAULT_DECIDER_SYSTEM_PROMPT.replace("{robot_name}", character.name).replace(
            "{robot_context}", character.description
        )
        if character.vad_instructions:
            system_prompt += f"\n\n# Additional instructions\n\n{character.vad_instructions}"
        return system_prompt

    def _build_user_message(
        self,
        accumulated_text: str,
        robot_name: str,
        gaze_engagement: GazeEngagementState | None,
    ) -> str:
        """Build the free-form text user message sent to the LLM."""
        parts: list[str] = []
        if self.state.conversation_log:
            now = asyncio.get_running_loop().time()
            parts.append("Recent conversation:")
            for ts, speaker, entry_text in self.state.conversation_log:
                parts.append(f'[{round(now - ts)}s ago] {speaker}: "{entry_text}"')
            parts.append("")
        if gaze_engagement is not None:
            parts.append(
                f"Nearby people: {gaze_engagement.nearby_people_count} "
                f"(with gaze data: {gaze_engagement.nearby_people_with_gaze_data_count}, "
                f"looking at {robot_name}: {gaze_engagement.nearby_people_looking_at_robot_count})"
            )
            parts.append("")
        parts.append(f'New speech: "{accumulated_text}"')
        parts.append(f"Should {robot_name} speak now?")
        return "\n".join(parts)

    def _compute_wait_duration(self, score: int) -> float:
        """Compute wait duration from score. Higher score = shorter wait."""
        lower = self.config.lower_threshold
        upper = self.config.upper_threshold
        normalized = max(0.0, min(1.0, (score - lower) / (upper - lower)))
        return self.config.wait_max_s - normalized * (self.config.wait_max_s - self.config.wait_min_s)

    def _score_to_action(self, score: int, output_audio_is_playing: bool) -> AllResponseActions:
        """Map a score to an action via thresholds.

        While output audio is playing, any incoming speech yields the floor regardless of
        score (a dedicated interruption decider will replace this heuristic later).
        """
        if output_audio_is_playing:
            return ResponseAction.BEING_INTERRUPTED
        if score > self.config.upper_threshold:
            return ResponseAction.RESPOND
        if score < self.config.lower_threshold:
            return InternalResponseAction.IGNORE
        return InternalResponseAction.WAIT

    async def _call_llm(self, character_id: str, user_message: str) -> SpeakScoreOutput:
        """Call the LLM and return the parsed score + reasoning."""
        prompt_messages = cast(
            list[ChatCompletionMessageParam],
            [
                {"role": "system", "content": self._build_system_prompt(character_id)},
                {"role": "user", "content": user_message},
            ],
        )
        self.logger.debug("Verbal response decision with messages:\n%s", json.dumps(prompt_messages, indent=2))

        with self.tracer.start_as_current_span(
            "Response Decision Query",
            attributes={**self._telemetry_attributes},
        ) as span:
            span.set_attribute("gen_ai.request.body", json.dumps(prompt_messages, default=str))
            span.set_attribute("lightberry.user_message", user_message)
            chat_completion = cast(
                ChatCompletion,
                await call_and_race_coroutines(
                    self.config.multi_fire_query_count,
                    self._openai_client.chat.completions.create,
                    model=self.config.model,
                    messages=prompt_messages,
                    timeout=5.0,
                    response_format=SPEAK_SCORE_RESPONSE_FORMAT,
                    reasoning_effort="low",
                ),
            )
            self._token_counter.add_openai_usage(chat_completion.usage)
            raw_output = chat_completion.choices[0].message.content or ""
            span.set_attribute("gen_ai.response.body", raw_output)
            parsed = self._parse_score(raw_output)
            span.set_attribute("lightberry.score", parsed.score)
            span.set_attribute("lightberry.reasoning", parsed.reasoning)

        return parsed

    async def _wait_and_retry(
        self,
        accumulated_text: str,
        robot_name: str,
        verbal_input: Transcript,
        transcripts_used: list[Transcript],
        decision: ResponseDecision,
        gaze_engagement: GazeEngagementState | None,
        response_decided: Publisher[ResponseDecisionMessage],
    ) -> None:
        """Sleep for the configured wait, then re-query the LLM and commit to RESPOND or IGNORE."""
        buffer_snapshot = list(self.state.transcript_buffer)
        await asyncio.sleep(decision.wait_s)

        if self.state.transcript_buffer != buffer_snapshot:
            return

        retry_user_message = self._build_user_message(accumulated_text, robot_name, gaze_engagement)
        self.logger.info("LLM input (retry):\n%s", retry_user_message)
        retry_output = await self._call_llm(verbal_input.metadata.character_id, user_message=retry_user_message)
        if self.state.transcript_buffer != buffer_snapshot:
            return
        robot_speaking_now = RobotSpeakingWindows.get_segment_containing_time(asyncio.get_running_loop().time())
        retry_action = self._score_to_action(retry_output.score, robot_speaking_now is not None)
        if retry_action is InternalResponseAction.WAIT:
            retry_action = InternalResponseAction.IGNORE
        self.logger.info(
            'Retry decision: %s (score=%d/9, "%s") | "%s"',
            retry_action.value.upper(),
            retry_output.score,
            retry_output.reasoning,
            accumulated_text,
        )

        if retry_action is InternalResponseAction.IGNORE:
            self._log_entry(robot_name, "(decided to ignore after reevaluation)")
            self.state.transcript_buffer = [
                transcript for transcript in self.state.transcript_buffer if transcript not in transcripts_used
            ]
            self.state.ignored_chatter.append(verbal_input)
        else:
            self._log_entry(
                robot_name,
                "(interrupted by user after reevaluation)"
                if retry_action is ResponseAction.BEING_INTERRUPTED
                else "(decided to respond after reevaluation)",
            )
            await response_decided.publish(
                ResponseDecisionMessage(
                    metadata=transcripts_used[0].metadata,
                    action=retry_action,
                    transcripts_used=transcripts_used,
                )
            )

    def _parse_score(self, output: str) -> SpeakScoreOutput:
        """Parse the LLM output into a SpeakScoreOutput, clamping score to [0, 9]."""
        try:
            data = json.loads(output)
            score = max(0, min(9, int(data["score"])))
            reasoning = str(data.get("reasoning", ""))
            return SpeakScoreOutput(score=score, reasoning=reasoning)
        except json.JSONDecodeError, KeyError, ValueError, TypeError:
            self.logger.warning("Unparseable LLM output, defaulting to 0 | raw=%r", output)
            return SpeakScoreOutput(score=0, reasoning="parse_error")

    async def process_transcript(
        self,
        verbal_input: Subscribe[Transcript],
        gaze_engagement: SubscribeOptional[GazeEngagementState],
        response_decided: Publisher[ResponseDecisionMessage],
    ) -> None:
        """Process a transcript and decide what the robot should do."""
        start_time = asyncio.get_running_loop().time()

        if self.state.transcript_buffer and (
            self.state.transcript_buffer[-1].metadata.correlation_key == verbal_input.metadata.correlation_key
            or self.state.transcript_buffer[-1].is_interim
        ):
            self.state.transcript_buffer[-1] = verbal_input
        else:
            self.state.transcript_buffer.append(verbal_input)

        self._move_old_transcripts_to_ignored_chatter(verbal_input)
        transcripts_used = list(self.state.transcript_buffer)
        accumulated_text = " ".join([transcript.text.strip() for transcript in self.state.transcript_buffer])
        if not accumulated_text:
            return

        self._cancel_pending_retry()
        robot_name = Characters.get_character(verbal_input.metadata.character_id).name
        if not self.state.conversation_log:
            self._log_entry(robot_name, "(just booted up)")
        user_message = self._build_user_message(accumulated_text, robot_name, gaze_engagement)
        self.logger.info("LLM input:\n%s", user_message)
        llm_output = await self._call_llm(verbal_input.metadata.character_id, user_message=user_message)
        overlap_s = RobotSpeakingWindows.overlap_seconds(
            verbal_input.metadata.transcript_start_time_s, verbal_input.metadata.transcript_end_time_s
        )
        action = self._score_to_action(llm_output.score, overlap_s >= self.config.min_overlap_for_interruption_s)
        wait_s = (
            self._compute_wait_duration(llm_output.score)
            if action is InternalResponseAction.WAIT
            else self.config.wait_max_s
            if action is ResponseAction.BEING_INTERRUPTED
            else 0.0
        )
        decision = ResponseDecision(
            action=action, score=llm_output.score, reasoning=llm_output.reasoning, wait_s=wait_s
        )

        latency_ms = int((asyncio.get_running_loop().time() - start_time) * 1000)
        self.logger.info(
            'Decision: %s (score=%d/9, "%s", wait=%.1f, %dms%s) | "%s"',
            action.value.upper(),
            llm_output.score,
            llm_output.reasoning,
            wait_s,
            latency_ms,
            f", overlap={overlap_s:.2f}s" if action is ResponseAction.BEING_INTERRUPTED else "",
            accumulated_text,
        )
        self._process_transcript_latency.record(latency_ms)

        self._log_entry("Someone", accumulated_text)

        match decision.action:
            case InternalResponseAction.IGNORE:
                self._log_entry(robot_name, "(decided to ignore)")
                self.state.transcript_buffer = [
                    transcript for transcript in self.state.transcript_buffer if transcript not in transcripts_used
                ]
                self.state.ignored_chatter.append(verbal_input)
            case ResponseAction.RESPOND:
                self._log_entry(robot_name, "(decided to respond)")
                await response_decided.publish(
                    ResponseDecisionMessage(
                        metadata=transcripts_used[0].metadata,
                        action=decision.action,
                        transcripts_used=transcripts_used,
                    )
                )
            case ResponseAction.BEING_INTERRUPTED:
                self._log_entry(
                    robot_name,
                    f"(interrupted by user, will reevaluate after {decision.wait_s:.1f}s before responding)",
                )
                await response_decided.publish(
                    ResponseDecisionMessage(
                        metadata=transcripts_used[0].metadata,
                        action=decision.action,
                        transcripts_used=transcripts_used,
                    )
                )
                self._spawn_retry(
                    accumulated_text,
                    robot_name,
                    verbal_input,
                    transcripts_used,
                    decision,
                    gaze_engagement,
                    response_decided,
                )
            case InternalResponseAction.WAIT:
                self._log_entry(
                    robot_name,
                    f"(decided to wait {decision.wait_s:.1f}s before reevaluating if it should speak next)",
                )
                self._spawn_retry(
                    accumulated_text,
                    robot_name,
                    verbal_input,
                    transcripts_used,
                    decision,
                    gaze_engagement,
                    response_decided,
                )
# now what i want to do is, in the current codebase i wanna make the inteeruptions
#   flow allign with what is described in the paper. for that i feel there are 2 main    
#   segments:1. the immediate yeild thing, i feel that in this codebase the immediate  
#   yeild is not wired and planned properly, so we need to look into that in accordance
#   to the paper as well. 2. adding peroper intent classification LLM that properly    
#   classifies the intent and suggests what needs to be does in this interruption. lets
#   start with the 2nd point for now. here i want to you give me proper implementation 
#   plan doc with all the code changes and everything. i want to make sure that these  
#   changes follow how clean the current codebase is, and sure not just just add a new 
#   patch but to make a proper clean solution code. DO NOT make any code changes yet  