import dataclasses
from datetime import UTC, datetime, timedelta
from enum import Enum

import numpy as np

from brains_server.brains.message_types import TimestampedImage
from brains_server.task_system.task import Publisher, Subscribe, Task, TaskConfig, Timer, dont_instrument
from brains_server.utils.data_types import PcmAudioSamples
from lightberry.v1 import robot_status_pb2


class Health(Enum):
    """Binary health status."""

    UNHEALTHY = 0
    HEALTHY = 1


class BatteryLevelHealth(Enum):
    """Battery health classification."""

    NORMAL = 1
    LOW = 2
    CRITICAL = 3


@dataclasses.dataclass(frozen=True)
class RobotHealth:
    """Robot health status."""

    #: Battery level status.
    battery_level: BatteryLevelHealth
    #: Whether the audio input is healthy.
    audio_input_health: Health
    #: Whether the video input is healthy.
    video_input_health: Health


@dataclasses.dataclass(frozen=True)
class AudioHealthMetrics:
    """Computed audio health metrics."""

    #: Total number of audio samples in the rolling window.
    number_of_samples: int
    #: Root-mean-square amplitude (linear, normalized to full scale).
    root_mean_square: float
    #: Peak amplitude (linear, normalized to full scale).
    peak_amplitude: float
    #: Estimated noise root-mean-square amplitude (linear, normalized to full scale).
    noise_root_mean_square: float
    #: Estimated signal root-mean-square amplitude (linear, normalized to full scale).
    signal_root_mean_square: float
    #: Root-mean-square level in decibels relative to full scale.
    root_mean_square_decibels_full_scale: float
    #: Peak level in decibels relative to full scale.
    peak_decibels_full_scale: float
    #: Noise level in decibels relative to full scale.
    noise_decibels_full_scale: float
    #: Signal-to-noise ratio in decibels.
    signal_to_noise_ratio_decibels: float


class HealthTaskConfig(TaskConfig):
    """Robot health task configuration."""

    #: How often to publish metrics computed over the rolling buffer.
    audio_health_check_interval: timedelta = timedelta(seconds=1)
    #: How often to check video health.
    video_check_interval: timedelta = timedelta(seconds=1)
    #: Threshold for the battery being considered low.
    low_battery_threshold_percent: float = 0.2
    #: Sampling rate of the incoming audio stream, in Hertz.
    input_audio_sampling_rate_hz: int


@dataclasses.dataclass
class AudioHealthTaskState:
    """Robot health task state."""

    #: Estimated noise floor in linear root-mean-square units.
    noise_rms: float | None = None
    #: Rolling window of recent audio chunks (approximately one publish interval).
    rolling_audio: list[PcmAudioSamples] = dataclasses.field(default_factory=list)
    #: The battery health status.
    battery_health: BatteryLevelHealth = BatteryLevelHealth.NORMAL
    #: The audio input health status.
    audio_health: Health = Health.HEALTHY
    #: The video input health status.
    video_health: Health = Health.HEALTHY
    #: The cloud timestamp of the last image received.
    last_image_received_time: datetime | None = None


class RobotHealthTask(Task):
    """Track health of the robot."""

    slog_channel = "session"

    config: HealthTaskConfig
    state: AudioHealthTaskState

    def _get_robot_health(self) -> RobotHealth:
        return RobotHealth(
            battery_level=self.state.battery_health,
            audio_input_health=self.state.audio_health,
            video_input_health=self.state.video_health,
        )

    @dont_instrument
    async def populate_audio_buffer(self, input_audio_chunk: Subscribe[PcmAudioSamples]) -> None:
        """Populate the rolling audio buffer used by `publish_audio_health`."""
        if input_audio_chunk.size == 0:
            return

        self.state.rolling_audio.append(input_audio_chunk)

    @dont_instrument
    async def handle_robot_status(
        self, robot_status: Subscribe[robot_status_pb2.RobotStatus], health_status: Publisher[RobotHealth]
    ) -> None:
        """Handle incoming robot status updates."""
        battery_level_health = BatteryLevelHealth.NORMAL
        if robot_status.battery_level_percent <= self.config.low_battery_threshold_percent // 2:
            battery_level_health = BatteryLevelHealth.CRITICAL
        elif robot_status.battery_level_percent <= self.config.low_battery_threshold_percent:
            battery_level_health = BatteryLevelHealth.LOW

        # Publish the health on edges
        if battery_level_health != self.state.battery_health:
            self.state.battery_health = battery_level_health
            await health_status.publish(self._get_robot_health())

    @dont_instrument
    async def publish_audio_health(
        self, audio_health_check_interval: Timer, health_status: Publisher[RobotHealth]
    ) -> None:
        """Computes basic audio health metrics from input PCM audio."""
        if not self.state.rolling_audio:
            self.logger.warning("WARN: No audio from robot")
            self.state.audio_health = Health.UNHEALTHY
            await health_status.publish(self._get_robot_health())
            return

        # Compute over the rolling window
        samples = (
            self.state.rolling_audio[0]
            if len(self.state.rolling_audio) == 1
            else np.concatenate(list(self.state.rolling_audio))
        ).astype(np.float32) / 32768.0

        audio_health = Health.HEALTHY
        if np.all(samples == 0):
            audio_health = Health.UNHEALTHY
            self.logger.warning("WARN: Audio input is silence (all zeros)")

        expected_window_samples = audio_health_check_interval.total_seconds() * self.config.input_audio_sampling_rate_hz
        if len(samples) < expected_window_samples // 1.1:
            audio_health = Health.UNHEALTHY
            self.logger.warning(
                "WARN: Insufficient audio samples (have=%d, need=%d)",
                len(samples),
                int(expected_window_samples),
            )

        self.state.rolling_audio.clear()

        # Publish the health on edges
        if self.state.audio_health != audio_health:
            self.state.audio_health = audio_health
            await health_status.publish(self._get_robot_health())

    @dont_instrument
    async def recieve_video(
        self,
        image: Subscribe[TimestampedImage],  # noqa: ARG002
    ) -> None:
        """Receive video frames to track last received time."""
        self.state.last_image_received_time = datetime.now(UTC)

    @dont_instrument
    async def publish_video_health(self, video_check_interval: Timer, health_status: Publisher[RobotHealth]) -> None:
        """Computes basic video health metrics from input video frames."""
        if not self.state.last_image_received_time:
            return

        time_since_last_frame = datetime.now(UTC) - self.state.last_image_received_time
        video_health = Health.HEALTHY
        if time_since_last_frame > video_check_interval:
            self.logger.warning(
                "No video frames received in the last %.2f seconds", time_since_last_frame.total_seconds()
            )
            video_health = Health.UNHEALTHY

        if self.state.video_health != video_health:
            self.state.video_health = video_health
            await health_status.publish(self._get_robot_health())
