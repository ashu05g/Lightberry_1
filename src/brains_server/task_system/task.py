"""Task system.

Examples:
```python
from dataclasses import dataclass


class MyTaskConfig(TaskConfig):
    #: The frequency to call `increment` method.
    increment_tick: timedelta = timedelta(seconds=1)
    #: The value to increment `accumulated_value` by every second.
    increment_per_tick: int = 1


@dataclass
class MyTaskState:
    #: The accumulated value.
    accumulated_value: int = 0


class MyTask(Task):
    config: MyTaskConfig
    state: MyTaskState

    async def increment(self, increment_tick: Timer) -> PublishTo[int, "output"]:
        "Increment the accumulated value every second."
        self.state.accumulated_value += self.config.increment_per_tick
        return self.state.accumulated_value

    async def decrement(self, input_value: Subscribe[int]) -> PublishTo[int, "output"]:
        "Decrement the accumulated value by `input_value`."
        self.state.accumulated_value -= input_value
        return self.state.accumulated_value
```
"""

import abc
import inspect
import logging
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from enum import Enum
from typing import TYPE_CHECKING, Annotated, Any, Final, LiteralString, NewType

if TYPE_CHECKING:
    from opentelemetry.trace.span import SpanContext

from pydantic import BaseModel

from brains_server.external_services.open_telemetry import get_meter, get_tracer
from brains_server.logging.session_logger_adapter import SlogLoggerAdapter
from brains_server.task_system.utility_types import NamedCallable


class SubscriptionType(Enum):
    """Subscription types."""

    #: Receive every message published to the channel.
    EVERY_MESSAGE = "every_message"
    #: Receive only the latest message published to the channel.
    LATEST_MESSAGE = "latest_message"
    #: Receive the latest message published to the channel if one is available, otherwise None.
    LATEST_MESSAGE_OPTIONAL = "latest_message_optional"


#: Subscribe to every message on the channel.
#:
#: Example:
#: >>> async def process(self, input_data: Subscribe[SomeType]) -> None:
#: ...     """The `process` method will be called for every message on the channel attached to `input_data`."""
type Subscribe[T] = Annotated[T, SubscriptionType.EVERY_MESSAGE]

#: Subscribe to only the latest message on the channel. You can only use this subscription type in combination with either a Timer or a normal `Subscribe`.
#:
#: Example:
#: >>> async def process(self, input_data: Subscribe[SomeType], latest_input_data: SubscribeLatest[SomeType]) -> None:
#: ...     """The `process` method will be called for every `input_data` message and will sample the latest message on the channel attached to `latest_input_data`."""
type SubscribeLatest[T] = Annotated[T, SubscriptionType.LATEST_MESSAGE]

#: Subscribe to the latest message on the channel if one is available, otherwise None. You can only use this subscription type in combination with either a Timer or a normal `Subscribe`.
#:
#: Example:
#: >>> async def process(self, input_data: Subscribe[SomeType], maybe_input_data: SubscribeOptional[SomeType]) -> None:
#: ...     """The `process` method will be called for every `input_data` message and will sample the latest message on the channel attached to `maybe_input_data`."""
type SubscribeOptional[T] = Annotated[T, SubscriptionType.LATEST_MESSAGE_OPTIONAL] | None

#: Publish a return value to the specified output channel.
#:
#: Example:
#: >>> async def process(self, input_data: Subscribe[SomeType]) -> PublishTo[int, Literal["result"]]:
#: ...     """Will publish an int to the 'result' channel when the function returns."""
type PublishTo[T, channel_name: LiteralString] = Annotated[T, channel_name]

#: Ensure a function is called periodically based on the time specified in its configuration.
#:
#: Example:
#: >>> async def process(self, clock: Timer) -> PublishTo[float, Literal["seconds"]]:
#: ...     """Will be called periodically based on the timer interval."""
#: ...     return clock.total_seconds()
Timer = NewType("Timer", timedelta)


class Publisher[T](typing.Protocol):
    """Publisher to publish values onto output channels.

    Examples:
    >>> class MyTask(Task):
    ...     async def generate(self, input: Subscribe[int], publisher: Publisher[int]) -> None:
    ...         await publisher.publish(input + 1)
    ...         await publisher.publish(input + 2)
    ...         await publisher.publish(input + 3)
    """

    async def publish(self, value: T, span_context: SpanContext | None = None) -> None: ...


@dataclass
class ChannelData:
    """Data about a channel."""

    #: The type of data expected from the channel.
    data_type: type
    #: The name of the channel to subscribe to.
    channel_name: str


@dataclass
class SubscriptionData(ChannelData):
    """Data about a subscription."""

    #: The type of subscription.
    subscription_type: SubscriptionType = SubscriptionType.EVERY_MESSAGE


@dataclass
class OutputData(ChannelData):
    """Data about an output."""


class MethodTriggerType(abc.ABC):
    """Trigger for a method."""

    @abc.abstractmethod
    def get_name(self) -> str:
        """Get the name of the trigger."""


@dataclass(eq=True, frozen=True)
class MethodTimerTrigger(MethodTriggerType):
    """Timer-based trigger for a method."""

    #: The name of the timer that triggers this method.
    #: Must correspond to a `timedelta` field in the task's config.
    timer_name: str

    def get_name(self) -> str:
        """Get the name of the trigger."""
        return self.timer_name


@dataclass(eq=True, frozen=True)
class MethodSubscriptionTrigger(MethodTriggerType):
    """Subscription-based trigger for a method."""

    #: The name of the channel subscription that triggers this method.
    subscription_name: str

    def get_name(self) -> str:
        """Get the name of the trigger."""
        return self.subscription_name


@dataclass
class MethodChannelData:
    """Channel data for method connections."""

    #: The trigger for the method.
    method_trigger: MethodTriggerType
    #: Mapping from argument name to subscription data.
    subscriptions: dict[str, SubscriptionData]
    #: Mapping from argument name to output data.
    #: For the return we use the name specified in `PublishTo`.
    outputs: dict[str, OutputData]
    #: Output channel data for the return.
    #:
    #: Note that this `OutputData` will also be present in the `outputs` dict
    return_output: OutputData | None = None
    #: Whether to instrument the method.
    instrument: bool = True


class TaskConfig(BaseModel):
    """Base class for task configurations.

    Extend this class to define configuration schemas for your tasks. All fields will be validated with Pydantic when
    the task is instantiated or reconfigured.

    Examples:
    >>> class MyTaskConfig(TaskConfig):
    ...     model: str = "gpt-9001"
    """


def dont_instrument[T](func: T) -> T:
    """Mark a function to not be instrumented by OpenTelemetry."""
    func.dont_instrument = True  # type: ignore[attr-defined]
    return func


def _get_subscription_info(type_hint: Any) -> tuple[type, SubscriptionType] | None:  # noqa: ANN401
    """Check if type hint is `Subscribe` or `SubscribeLatest`.

    Returns:
        A tuple of (base_type, subscription_type) if the type is a subscription.
    """
    if typing.get_origin(type_hint) is Subscribe:
        return typing.get_args(type_hint)[0], SubscriptionType.EVERY_MESSAGE
    if typing.get_origin(type_hint) is SubscribeLatest:
        return typing.get_args(type_hint)[0], SubscriptionType.LATEST_MESSAGE
    if typing.get_origin(type_hint) is SubscribeOptional:
        return typing.get_args(type_hint)[0], SubscriptionType.LATEST_MESSAGE_OPTIONAL
    return None


def _get_publisher_type(type_hint: Any) -> type | None:  # noqa: ANN401
    """Check if type hint is Publisher[T].

    Returns:
        A tuple of (element_type) if the type is a publisher.
    """
    if typing.get_origin(type_hint) is Publisher:
        if args := typing.get_args(type_hint):
            return args[0]
        raise ValueError("Publisher must have a type argument, e.g., Publisher[int]")
    return None


def _get_publish_to_type(type_hint: Any) -> tuple[type, str] | None:  # noqa: ANN401
    """Check if type hint is PublishTo[T, 'channel_name'].

    Returns:
        A tuple of (is_publish_to, base_type, channel_name).
    """
    if typing.get_origin(type_hint) is PublishTo:
        publish_type, channel_name = typing.get_args(type_hint)
        channel_name_args = typing.get_args(channel_name)
        if not channel_name_args or not isinstance(channel_name_args[0], str):
            raise ValueError(
                'PublishTo must have a string literal as the channel name, e.g. PublishTo[int, Literal["output"]]'
            )
        return publish_type, channel_name_args[0]
    return None


class TaskMethodError(ValueError):
    """Error raised for invalid task method definitions."""

    def __init__(self, method: Any, message: str) -> None:  # noqa: ANN401
        self.file = inspect.getfile(method)
        _, self.error_line = inspect.getsourcelines(method)
        self.method = method
        self.message = message
        super().__init__(f"Error at {self.file}:{self.error_line}\nTask method {method.__qualname__}: {message}")


def _parse_task_method(method: Any) -> MethodChannelData | None:  # noqa: ANN401
    """Parse a method to extract channel data if it uses task annotations.

    Returns None if the method doesn't use our task annotations. Raises ValueError if the method uses annotations
    incorrectly.
    """
    type_hints = typing.get_type_hints(method)
    return_hint = type_hints.pop("return", None)

    subscriptions: dict[str, SubscriptionData] = {}
    outputs: dict[str, OutputData] = {}
    method_trigger: MethodTriggerType | None = None
    unannotated_args: list[str] = []

    for arg_name, arg_type in type_hints.items():
        if arg_name == "self":
            continue

        # Check for Subscribe/SubscribeLatest
        if maybe_subscription_info := _get_subscription_info(arg_type):
            if maybe_subscription_info[1] is SubscriptionType.EVERY_MESSAGE:
                if method_trigger is not None:
                    raise TaskMethodError(
                        method,
                        f"Task methods must have exactly one Subscription or Timer argument, but found both '{method_trigger.get_name()}' and '{arg_name}'",
                    )
                method_trigger = MethodSubscriptionTrigger(subscription_name=arg_name)
            subscriptions[arg_name] = SubscriptionData(
                data_type=maybe_subscription_info[0],
                channel_name=arg_name,
                subscription_type=maybe_subscription_info[1],
            )
            continue

        # Check for Timer
        if arg_type is Timer:
            if method_trigger is not None:
                raise TaskMethodError(
                    method,
                    f"Task methods can only have one Timer argument, but found both '{method_trigger.get_name()}' and '{arg_name}'",
                )
            method_trigger = MethodTimerTrigger(timer_name=arg_name)
            continue

        # Check for Publisher
        if maybe_publisher_type := _get_publisher_type(arg_type):
            outputs[arg_name] = OutputData(data_type=maybe_publisher_type, channel_name=arg_name)
            continue

        # Not a recognized task annotation
        unannotated_args.append(arg_name)

    maybe_publish_to = _get_publish_to_type(return_hint)

    # Skip any methods that don't have a task trigger
    if method_trigger is None:
        # Raise an error if there's a SubscribeLatest or PublishTo present without a trigger
        if subscriptions or maybe_publish_to is not None:
            raise TaskMethodError(
                method, "Task methods must have exactly one Subscription or Timer argument to trigger them"
            )
        return None

    # Check return type for PublishTo
    return_output: OutputData | None = None
    if maybe_publish_to is not None:
        return_output = OutputData(data_type=maybe_publish_to[0], channel_name=maybe_publish_to[1])
        outputs[maybe_publish_to[1]] = return_output
    elif return_hint is not None and return_hint is not type(None):
        # Has task annotations but returns something other than None or PublishTo
        raise TaskMethodError(
            method, f"Task methods must return None or PublishTo[T, 'channel_name'], got {return_hint}"
        )

    # All arguments in a task method must be task annotations
    if unannotated_args:
        raise TaskMethodError(
            method,
            f"All arguments must use task annotations (Subscribe, SubscribeLatest, SubscribeOptional, Timer, or Publisher), but these arguments don't: {unannotated_args}",
        )

    # Task methods must be async
    if not inspect.iscoroutinefunction(method):
        raise TaskMethodError(method, "Task methods must be async")

    return MethodChannelData(
        subscriptions=subscriptions,
        outputs=outputs,
        method_trigger=method_trigger,
        return_output=return_output,
        instrument=not getattr(method, "dont_instrument", False),
    )


def _parse_task_start_up(method: Any) -> dict[str, OutputData]:  # noqa: ANN401
    """Parse the constructor for the task to find free floating publishers."""
    type_hints = typing.get_type_hints(method)
    type_hints.pop("return", None)
    publishers: dict[str, OutputData] = {}

    for arg_name, arg_type in type_hints.items():
        if arg_name == "self":
            continue

        if maybe_publisher_type := _get_publisher_type(arg_type):
            publishers[arg_name] = OutputData(data_type=maybe_publisher_type, channel_name=arg_name)
    return publishers


def _validate_timer_config_fields(task_name: str, config_type: type, timer_names: set[str]) -> None:
    """Validate that all timer names have corresponding timedelta fields in config.

    Raises ValueError if any timer name is missing from the config or has wrong type.
    """
    if config_type is TaskConfig:
        if timer_names:
            raise ValueError(
                f"Task '{task_name}' uses Timer arguments {timer_names} but has no custom config. "
                f"Define a TaskConfig subclass with timedelta fields for each timer."
            )
        return

    # Get the config's field annotations
    config_hints = typing.get_type_hints(config_type)

    for timer_name in timer_names:
        if timer_name not in config_hints:
            raise ValueError(
                f"Task '{task_name}' has Timer argument '{timer_name}' but config "
                f"'{config_type.__name__}' has no field '{timer_name}'. "
                f"Add '{timer_name}: timedelta' to your config class."
            )

        field_type = config_hints[timer_name]
        if field_type is not timedelta:
            raise ValueError(
                f"Task '{task_name}' has Timer argument '{timer_name}' but config field "
                f"'{timer_name}' has type '{field_type}', expected 'timedelta'."
            )


#: The special `on_start` method name.
ON_START_NAME: Final = "on_start"


class TaskMeta(type):
    """Metaclass for Task to collect input and output channels."""

    #: Mapping from publisher name to output data for publishers used in `on_start`.
    on_start_publishers: dict[str, OutputData]

    #: Mapping from channel name to subscription data for input channels.
    _input_channels: Mapping[str, SubscriptionData]
    #: Mapping from channel name to channel data for output channels.
    _output_channels: Mapping[str, OutputData]
    #: Set of timer names used by this task's methods.
    _timer_names: set[str]

    def __new__(cls, name: str, bases: tuple[type, ...], attrs: dict[str, Any]) -> TaskMeta:
        new_class = super().__new__(cls, name, bases, attrs)

        # Collect input and output channels information
        input_channels: dict[str, SubscriptionData] = {}
        output_channels: dict[str, OutputData] = {}
        all_timer_names: set[str] = set()

        # First, check the on_start method for free-floating publishers
        new_class.on_start_publishers = _parse_task_start_up(on_start) if (on_start := attrs.get(ON_START_NAME)) else {}
        output_channels.update(dict(new_class.on_start_publishers.items()))

        # Find task methods
        for attribute_name, attribute_value in attrs.items():
            # Skip private methods and non-methods
            if not callable(attribute_value) or attribute_name == ON_START_NAME:
                continue

            # Try to parse as a task method
            if channel_data := _parse_task_method(attribute_value):
                # Attach channel_data to the method
                attribute_value.channel_data = channel_data

                # Collect timer name if present
                if isinstance(channel_data.method_trigger, MethodTimerTrigger):
                    all_timer_names.add(channel_data.method_trigger.get_name())

                # Collect input channels from subscriptions
                for subscription_info in channel_data.subscriptions.values():
                    if existing := input_channels.get(subscription_info.channel_name):
                        if existing != subscription_info:
                            raise ValueError(
                                f"Conflicting subscription types for channel {subscription_info.channel_name}: "
                                f"{existing} vs {subscription_info}"
                            )
                    else:
                        input_channels[subscription_info.channel_name] = subscription_info

                # Collect output channels
                for output_info in channel_data.outputs.values():
                    if existing := output_channels.get(output_info.channel_name):
                        if existing != output_info:
                            raise ValueError(
                                f"Conflicting output channel types for channel {output_info.channel_name}: "
                                f"{existing} vs {output_info}"
                            )
                    else:
                        output_channels[output_info.channel_name] = output_info

        # Validate timer names against config type
        if all_timer_names:
            config_type = new_class.get_config_type()
            _validate_timer_config_fields(name, config_type, all_timer_names)

        # Sort channels by name for consistency
        new_class._input_channels = {name: input_channels[name] for name in sorted(input_channels)}
        new_class._output_channels = {name: output_channels[name] for name in sorted(output_channels)}
        new_class._timer_names = all_timer_names

        return new_class

    def get_task_methods(cls) -> list[tuple[NamedCallable[..., Any], MethodChannelData]]:
        """Get the task methods with their channel data."""
        method_info = []
        for attr_name in dir(cls):
            method = getattr(cls, attr_name, None)
            if callable(method) and hasattr(method, "channel_data"):
                method_info.append((method, method.channel_data))
        return method_info

    def get_input_channels(cls) -> Mapping[str, SubscriptionData]:
        """Get the input channel information."""
        return cls._input_channels

    def get_output_channels(cls) -> Mapping[str, ChannelData]:
        """Get the output channel information."""
        return cls._output_channels

    def _get_class_field_type(cls, field: str) -> type:
        """Get the type of a field in the config.

        Args:
            field: The field name to get the type for.

        Returns:
            The type of the field.

        Raises:
            ValueError: If the field does not exist.
        """
        for base in inspect.getmro(cls):
            annotations = inspect.get_annotations(base)
            if field in annotations:
                return annotations[field]
        raise ValueError(f"Task {cls.__name__} does not have a {field} member.")

    def get_config_type(cls) -> type[TaskConfig]:
        """Get the config type for this task."""
        config_type = cls._get_class_field_type("config")
        if not issubclass(config_type, TaskConfig):
            raise TypeError(f"Task {cls.__name__} has config type {config_type} which is not a TaskConfig subclass.")
        return config_type

    def get_state_type(cls) -> type[Any]:
        """Get the state type for this task."""
        return cls._get_class_field_type("state")


class Task(metaclass=TaskMeta):
    """Base class for all tasks in the DSL.

    * A task has a configuration and a state.
    * The configuration is provided when the task is created or reconfigured.
    * When the task is reconfigured, the state is preserved but all other member variables are reset.

    The primary way a task processes data is via its methods, which can use special type annotations to
    declare input and output channels.

    Another way it can perform work is by taking `Publisher` arguments in to `__init__` and handing them off to other
    parts of the system. This is useful for IO callbacks but should be avoided where possible in favor of task methods.

    Examples:
    >>> from typing import Literal
    >>> class MyTask(Task):
    ...     async def multiply(self, input_data: Subscribe[int]) -> PublishTo[int, Literal["doubled"]]:
    ...         return input_data * 2
    >>> MyTask.get_input_channels()
    {'input_data': SubscriptionData(data_type=<class 'int'>, channel_name='input_data', subscription_type=<SubscriptionType.EVERY_MESSAGE: 'every_message'>)}
    >>> MyTask.get_output_channels()
    {'doubled': OutputData(data_type=<class 'int'>, channel_name='doubled')}
    """

    #: The configuration for this task.
    config: TaskConfig
    #: The state preserved across reconfiguration events.
    state: None

    def __init__(
        self, instance_name: str, config: TaskConfig, opentelemetry_attributes: Mapping[str, str] | None = None
    ) -> None:
        """Construct the task.

        Args:
            instance_name: The name of this task instance.
            config: The configuration for this task.
            opentelemetry_attributes: Additional telemetry attributes for this task instance.
        """
        self.instance_name = instance_name
        self.config = config
        self.state = state_type() if (state_type := self.__class__.get_state_type()) else None

        self.logger = SlogLoggerAdapter(
            logging.getLogger(f"{self.__class__.__name__}({self.instance_name})"),
            default_slog_channel=getattr(self.__class__, "slog_channel", None),
        )
        self.opentelemetry_attributes = {
            "lightberry.task": self.__class__.__name__,
            "lightberry.task_instance": self.instance_name,
            **(opentelemetry_attributes or {}),
        }
        self.tracer = get_tracer(attributes=self.opentelemetry_attributes)
        self.meter = get_meter(attributes=self.opentelemetry_attributes)

    async def on_stop(self) -> None:
        """Called when the task is being stopped.

        Override this method to perform any cleanup before the task is stopped.
        """
