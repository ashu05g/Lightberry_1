from datetime import timedelta
from typing import Literal

import pytest

from brains_server.task_system.task import (
    MethodChannelData,
    MethodSubscriptionTrigger,
    MethodTimerTrigger,
    Publisher,
    PublishTo,
    Subscribe,
    SubscribeLatest,
    SubscriptionType,
    Task,
    TaskConfig,
    Timer,
    _parse_task_method,
)


class TestParseTaskMethod:
    def test_simple_subscribe_method(self) -> None:
        async def process(self, data: Subscribe[int]) -> None:
            pass

        result = _parse_task_method(process)
        assert result is not None
        assert "data" in result.subscriptions
        assert result.subscriptions["data"].data_type is int
        assert result.subscriptions["data"].subscription_type == SubscriptionType.EVERY_MESSAGE
        assert result.method_trigger == MethodSubscriptionTrigger(subscription_name="data")
        assert result.return_output is None

    def test_subscribe_with_publish_to(self) -> None:
        async def process(self, data: Subscribe[int]) -> PublishTo[str, Literal["output"]]:
            return str(data)

        result = _parse_task_method(process)
        assert result is not None
        assert "data" in result.subscriptions
        assert result.return_output is not None
        assert result.return_output.data_type is str
        assert result.return_output.channel_name == "output"
        assert "output" in result.outputs

    def test_timer_method(self) -> None:
        async def tick(self, clock: Timer) -> PublishTo[float, Literal["seconds"]]:
            return clock.total_seconds()

        result = _parse_task_method(tick)
        assert result is not None
        assert result.method_trigger == MethodTimerTrigger(timer_name="clock")
        assert len(result.subscriptions) == 0
        assert result.return_output is not None
        assert result.return_output.channel_name == "seconds"

    def test_timer_with_subscribe_latest(self) -> None:
        async def process(self, clock: Timer, context: SubscribeLatest[str]) -> None:
            pass

        result = _parse_task_method(process)
        assert result is not None
        assert result.method_trigger == MethodTimerTrigger(timer_name="clock")
        assert "context" in result.subscriptions
        assert result.subscriptions["context"].subscription_type == SubscriptionType.LATEST_MESSAGE

    def test_publisher_argument_is_allowed(self) -> None:
        async def generate(self, output: Publisher[int]) -> None:
            await output.publish(1)

        _parse_task_method(generate)

    def test_publish_to_without_trigger_not_allowed(self) -> None:
        async def generate(self) -> PublishTo[int, Literal["output"]]:
            return 1

        with pytest.raises(
            ValueError, match="Task methods must have exactly one Subscription or Timer argument to trigger them"
        ):
            _parse_task_method(generate)

    def test_multiple_subscriptions(self) -> None:
        async def combine(self, a: Subscribe[int], b: SubscribeLatest[str]) -> PublishTo[str, Literal["result"]]:
            return f"{b}: {a}"

        result = _parse_task_method(combine)
        assert result is not None
        assert "a" in result.subscriptions
        assert "b" in result.subscriptions
        assert result.subscriptions["a"].subscription_type == SubscriptionType.EVERY_MESSAGE
        assert result.subscriptions["b"].subscription_type == SubscriptionType.LATEST_MESSAGE

    def test_non_task_method_returns_none(self) -> None:
        async def regular_method(self, x: int) -> str:
            return str(x)

        result = _parse_task_method(regular_method)
        assert result is None

    def test_sync_method_raises(self) -> None:
        def sync_method(self, data: Subscribe[int]) -> None:
            pass

        with pytest.raises(ValueError, match="must be async"):
            _parse_task_method(sync_method)

    def test_mixed_annotations_raises(self) -> None:
        async def bad_method(self, data: Subscribe[int], x: float) -> None:
            pass

        with pytest.raises(ValueError, match="must use task annotations"):
            _parse_task_method(bad_method)

    def test_timer_with_subscribe_raises(self) -> None:
        async def bad_timer(self, clock: Timer, data: Subscribe[int]) -> None:
            pass

        with pytest.raises(ValueError, match=r"Task methods must have exactly one Subscription or Timer argument.*"):
            _parse_task_method(bad_timer)

    def test_multiple_timers_in_method_raises(self) -> None:
        async def bad_method(self, timer_a: Timer, timer_b: Timer) -> None:
            pass

        with pytest.raises(ValueError, match="can only have one Timer argument"):
            _parse_task_method(bad_method)

    def test_invalid_return_type_raises(self) -> None:
        async def bad_return(self, data: Subscribe[int]) -> int:
            return 42

        with pytest.raises(ValueError, match="must return None or PublishTo"):
            _parse_task_method(bad_return)


class TestTask:
    def test_channel_collection(self) -> None:
        class MyTask(Task):
            async def process(self, input_data: Subscribe[int]) -> PublishTo[str, Literal["output"]]:
                return str(input_data)

        input_channels = MyTask.get_input_channels()
        output_channels = MyTask.get_output_channels()

        assert "input_data" in input_channels
        assert input_channels["input_data"].data_type is int
        assert "output" in output_channels
        assert output_channels["output"].data_type is str

    def test_multiple_methods(self) -> None:
        class MultiTask(Task):
            async def on_start(self, free_publisher: Publisher[float]) -> None:
                pass

            async def process_a(self, a: Subscribe[int]) -> PublishTo[int, Literal["doubled"]]:
                return a * 2

            async def process_b(self, b: Subscribe[str]) -> PublishTo[str, Literal["upper"]]:
                return b.upper()

        input_channels = MultiTask.get_input_channels()
        output_channels = MultiTask.get_output_channels()

        assert list(input_channels.keys()) == ["a", "b"]
        assert list(output_channels.keys()) == ["doubled", "free_publisher", "upper"]

    def test_timer_task(self) -> None:
        class TimerTaskConfig(TaskConfig):
            clock: timedelta

        class TimerTask(Task):
            config: TimerTaskConfig

            async def tick(self, clock: Timer) -> PublishTo[float, Literal["elapsed"]]:
                return clock.total_seconds()

        input_channels = TimerTask.get_input_channels()
        output_channels = TimerTask.get_output_channels()

        assert len(input_channels) == 0
        assert "elapsed" in output_channels

    def test_publisher_task(self) -> None:
        class StreamTask(Task):
            async def generate(self, trigger: Subscribe[int], output: Publisher[str]) -> None:
                for i in range(trigger):
                    await output.publish(str(i))

        input_channels = StreamTask.get_input_channels()
        output_channels = StreamTask.get_output_channels()

        assert "trigger" in input_channels
        assert "output" in output_channels

    def test_conflicting_input_channels_raises(self) -> None:
        with pytest.raises(ValueError, match="Conflicting subscription"):

            class BadTask(Task):
                async def method_a(self, data: Subscribe[int]) -> None:
                    pass

                async def method_b(self, data: Subscribe[str]) -> None:
                    pass

    def test_same_input_channel_same_type_ok(self) -> None:
        class OkTask(Task):
            async def method_a(self, data: Subscribe[int]) -> PublishTo[int, Literal["out_a"]]:
                return data

            async def method_b(self, data: Subscribe[int]) -> PublishTo[int, Literal["out_b"]]:
                return data * 2

        input_channels = OkTask.get_input_channels()
        assert "data" in input_channels
        assert input_channels["data"].data_type is int

    def test_regular_methods_ignored(self) -> None:
        class MixedTask(Task):
            async def task_method(self, data: Subscribe[int]) -> None:
                pass

            def helper(self, x: int) -> str:
                return str(x)

            async def async_helper(self, y: float) -> float:
                return y * 2

        input_channels = MixedTask.get_input_channels()
        assert "data" in input_channels
        # Only one input channel from the task method
        assert len(input_channels) == 1

    def test_channel_data_attached_to_method(self) -> None:
        class MyTask(Task):
            async def process(self, data: Subscribe[int]) -> PublishTo[str, Literal["output"]]:
                return str(data)

        assert hasattr(MyTask.process, "channel_data")
        channel_data: MethodChannelData = MyTask.process.channel_data
        assert "data" in channel_data.subscriptions
        assert channel_data.return_output is not None
        assert channel_data.return_output.channel_name == "output"


class TestTimerConfigValidation:
    def test_timer_without_config_raises(self) -> None:
        with pytest.raises(ValueError, match=r"uses Timer arguments.*but has no custom config"):

            class BadTimerTask(Task):
                async def tick(self, clock: Timer) -> None:
                    pass

    def test_timer_missing_config_field_raises(self) -> None:
        class IncompleteConfig(TaskConfig):
            other_field: str = "test"

        with pytest.raises(ValueError, match="has no field 'clock'"):

            class BadTimerTask(Task):
                config: IncompleteConfig

                async def tick(self, clock: Timer) -> None:
                    pass

    def test_timer_wrong_config_type_raises(self) -> None:
        class WrongTypeConfig(TaskConfig):
            clock: int  # Should be timedelta

        with pytest.raises(ValueError, match="expected 'timedelta'"):

            class BadTimerTask(Task):
                config: WrongTypeConfig

                async def tick(self, clock: Timer) -> None:
                    pass

    def test_timer_with_valid_config_ok(self) -> None:
        class ValidConfig(TaskConfig):
            my_timer: timedelta

        class ValidTimerTask(Task):
            config: ValidConfig

            async def tick(self, my_timer: Timer) -> PublishTo[float, Literal["elapsed"]]:
                return my_timer.total_seconds()

        output_channels = ValidTimerTask.get_output_channels()
        assert "elapsed" in output_channels

    def test_multiple_timers_with_valid_config_ok(self) -> None:
        class MultiTimerConfig(TaskConfig):
            fast_timer: timedelta
            slow_timer: timedelta

        class MultiTimerTask(Task):
            config: MultiTimerConfig

            async def fast_tick(self, fast_timer: Timer) -> PublishTo[int, Literal["fast"]]:
                return 1

            async def slow_tick(self, slow_timer: Timer) -> PublishTo[int, Literal["slow"]]:
                return 2

        output_channels = MultiTimerTask.get_output_channels()
        assert "fast" in output_channels
        assert "slow" in output_channels
