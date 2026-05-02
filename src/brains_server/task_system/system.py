"""Declarative system builder for composing task graphs."""

import asyncio
import contextlib
import typing
from collections.abc import Coroutine, Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, cast

from opentelemetry import trace
from opentelemetry.trace.span import SpanContext

from brains_server.external_services.open_telemetry import get_tracer
from brains_server.task_system.context import ContextProvider, _set_current_runner
from brains_server.task_system.task import (
    ChannelData,
    MethodChannelData,
    MethodSubscriptionTrigger,
    MethodTimerTrigger,
    SubscriptionData,
    SubscriptionType,
    Task,
    TaskConfig,
    Timer,
)
from brains_server.task_system.utility_types import NamedCallable


@dataclass
class Connection:
    """A connection between a source and sink in the task graph."""

    source: SystemInputHandle | TaskOutputHandle
    sink: TaskInputHandle | SystemOutputHandle


@dataclass
class SystemInputHandle:
    """Handle for a system-level input."""

    name: str
    _builder: SystemBuilder = field(repr=False)
    _inferred_type: type | None = field(default=None, repr=False)

    def send_to(self, sink: TaskInputHandle | TaskOutputHandle) -> Connection:
        """Connect this system input to a task input."""
        if not isinstance(sink, TaskInputHandle):
            raise TypeError(f"Cannot connect system input to {type(sink).__name__}")
        self._inferred_type = sink.data_type
        connection = Connection(source=self, sink=sink)
        self._builder.register_connection(connection)
        return connection

    @property
    def inferred_type(self) -> type | None:
        """Inferred type for this handle."""
        return self._inferred_type


@dataclass
class SystemOutputHandle:
    """Handle for a system-level output."""

    name: str
    _builder: SystemBuilder = field(repr=False)
    _inferred_type: type | None = field(default=None, repr=False)

    @property
    def inferred_type(self) -> type | None:
        """Inferred type for this handle."""
        return self._inferred_type

    def set_inferred_type(self, inferred_type: type) -> None:
        """Set the inferred type for this handle."""
        self._inferred_type = inferred_type

    def send_to(self, sink: TaskInputHandle | TaskOutputHandle) -> Connection:  # noqa: ARG002
        """Fake method to fix mypy type checking."""
        raise TypeError("You cannot send data **from** a system output. Outputs can only receive data.")


@dataclass
class TaskInputHandle:
    """Handle for a task's input channel."""

    task_name: str
    channel_name: str
    subscription_data: SubscriptionData
    _builder: SystemBuilder = field(repr=False)

    @property
    def data_type(self) -> type:
        return self.subscription_data.data_type

    def send_to(
        self,
        source: SystemInputHandle | SystemOutputHandle | TaskInputHandle | TaskOutputHandle,  # noqa: ARG002
    ) -> Connection:
        """Fake method to fix mypy type checking."""
        raise TypeError("You cannot send data **from** a task input. Inputs can only receive data.")


def _type_is_compatible(source_type: type | typing.TypeAliasType, sink_type: type | typing.TypeAliasType) -> bool:
    """Check if source_type can be assigned to sink_type."""
    if isinstance(source_type, typing.TypeAliasType):
        return isinstance(sink_type, typing.TypeAliasType) and source_type == sink_type
    if typing.get_origin(source_type) is not None:
        return typing.get_origin(source_type) == typing.get_origin(sink_type) and typing.get_args(
            source_type
        ) == typing.get_args(sink_type)
    return issubclass(source_type, cast(type, sink_type))


@dataclass
class TaskOutputHandle:
    """Handle for a task's output channel."""

    task_name: str
    channel_name: str
    channel_data: ChannelData
    _builder: SystemBuilder = field(repr=False)

    @property
    def data_type(self) -> type:
        return self.channel_data.data_type

    def send_to(self, sink: TaskInputHandle | TaskOutputHandle | SystemOutputHandle) -> Connection:
        """Connect this task output to a task input or system output."""
        if isinstance(sink, TaskInputHandle):
            # Validate: sink type must be same or parent of source type
            if not _type_is_compatible(self.data_type, sink.data_type):
                raise TypeError(
                    f"Type mismatch: {self.task_name}.{self.channel_name} "
                    f"({self.data_type.__name__}) cannot connect to "
                    f"{sink.task_name}.{sink.channel_name} ({sink.data_type.__name__})"
                )
        elif isinstance(sink, SystemOutputHandle):
            if sink.inferred_type is None:
                sink.set_inferred_type(self.data_type)
            elif not _type_is_compatible(self.data_type, sink.inferred_type):
                raise TypeError(
                    f"Type mismatch: {self.task_name}.{self.channel_name} "
                    f"({self.data_type.__name__}) cannot connect to "
                    f"system output {sink.name} ({sink.inferred_type.__name__})"
                )
        else:
            raise TypeError(f"Cannot connect task output to {type(sink).__name__}")
        connection = Connection(source=self, sink=sink)
        self._builder.register_connection(connection)
        return connection


class DeclarativeTask[T: Task]:
    """Wrapper providing attribute access to task channels."""

    def __init__(self, builder: SystemBuilder, name: str, task_class: type[T]) -> None:
        object.__setattr__(self, "_builder", builder)
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_task_class", task_class)

    @property
    def task_class(self) -> type[T]:
        return object.__getattribute__(self, "_task_class")

    def __getattr__(self, name: str) -> TaskOutputHandle | TaskInputHandle:
        """Get an output or input handle from the task."""
        task_class = object.__getattribute__(self, "_task_class")
        task_name = object.__getattribute__(self, "_name")
        builder = object.__getattribute__(self, "_builder")

        # Check outputs first
        if channel_data := task_class.get_output_channels().get(name):
            return TaskOutputHandle(task_name, name, channel_data, builder)

        # Then check inputs
        if subscription_data := task_class.get_input_channels().get(name):
            return TaskInputHandle(task_name, name, subscription_data, builder)

        raise AttributeError(
            f"Task {task_class.__name__} has no channel '{name}'.\n"
            f"Outputs: {list(task_class.get_output_channels().keys())}\n"
            f"Inputs: {list(task_class.get_input_channels().keys())}"
        )


class SystemBuilder:
    """Declarative builder for task graphs."""

    def __init__(self) -> None:
        self._tasks: dict[str, type[Task]] = {}
        self._system_inputs: dict[str, SystemInputHandle] = {}
        self._system_outputs: dict[str, SystemOutputHandle] = {}
        self._connections: list[Connection] = []

    def add_task[TaskT: Task](self, name: str, task_class: type[TaskT]) -> DeclarativeTask[TaskT]:
        """Add a task to the system."""
        if name in self._tasks:
            raise ValueError(f"Task with name {name} already exists in the system.")
        self._tasks[name] = task_class
        return DeclarativeTask(self, name, task_class)

    def input(self, name: str) -> SystemInputHandle:
        """Define a system input."""
        if name in self._system_inputs:
            raise ValueError(f"Input {name} is already defined.")
        handle = SystemInputHandle(name=name, _builder=self)
        self._system_inputs[name] = handle
        return handle

    def output(self, name: str) -> SystemOutputHandle:
        """Define a system output."""
        if name in self._system_outputs:
            raise ValueError(f"Output {name} is already defined.")
        handle = SystemOutputHandle(name=name, _builder=self)
        self._system_outputs[name] = handle
        return handle

    def register_connection(self, connection: Connection) -> None:
        """Register a connection in the graph."""
        self._connections.append(connection)

    def get_system_inputs(self) -> Mapping[str, type]:
        """Get system inputs with their inferred types."""
        return {
            name: handle.inferred_type
            for name, handle in self._system_inputs.items()
            if handle.inferred_type is not None
        }

    def get_connections(self) -> list[Connection]:
        """Get all connections in the graph."""
        return list(self._connections)

    def find_unconnected_input_channels(self) -> list[TaskInputHandle]:
        """Find task input channels that have no incoming connections."""
        connected_inputs: set[tuple[str, str]] = set()
        for connection in self._connections:
            if isinstance(connection.sink, TaskInputHandle):
                connected_inputs.add((connection.sink.task_name, connection.sink.channel_name))

        unconnected: list[TaskInputHandle] = []
        for task_name, task_class in self._tasks.items():
            for channel_name, subscription_data in task_class.get_input_channels().items():
                if (task_name, channel_name) not in connected_inputs:
                    unconnected.append(
                        TaskInputHandle(
                            task_name=task_name,
                            channel_name=channel_name,
                            subscription_data=subscription_data,
                            _builder=self,
                        )
                    )
        return unconnected

    def build(
        self,
        configs: Mapping[str, TaskConfig],
        outputs: Mapping[str, NamedCallable[[Any], None]] | None = None,
        context: dict[type[ContextProvider[Any]], Any] | None = None,
        opentelemetry_attributes: Mapping[str, str] | None = None,
        io_loop: asyncio.AbstractEventLoop | None = None,
    ) -> SystemRunner:
        """Build a `SystemRunner` from the current system definition.

        Args:
            configs: Mapping from task instance name to its config.
            outputs: Mapping from system output name to callback invoked on publish.
            context: Dictionary of context providers with initial values.
            opentelemetry_attributes: Additional telemetry attributes for the runner and its tasks.
            io_loop: Event loop used for IO. If not provided, a new loop is created.

        Returns:
            A  `SystemRunner` that can execute the defined system.
        """
        return SystemRunner(
            self,
            configs,
            outputs=outputs,
            context=context or {},
            opentelemetry_attributes=opentelemetry_attributes,
            io_loop=io_loop,
        )

    def get_tasks(self) -> list[tuple[str, type[Task]]]:
        """Get the tasks in the system.

        Returns:
            A list of (instance_name, task_class) tuples.
        """
        return sorted(self._tasks.items(), key=lambda item: item[0])


class Channel[T]:
    """A channel for passing messages between tasks.

    Supports both subscription callbacks (for every message) and latest value retrieval (for SubscribeLatest).
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._latest: T | None = None
        self._has_value = False
        self._subscribers: list[NamedCallable[[T, SpanContext | None], Coroutine[Any, Any, None]]] = []

    @property
    def name(self) -> str:
        return self._name

    def has_value(self) -> bool:
        """Check if any message has been published to this channel."""
        return self._has_value

    def get_latest(self) -> T | None:
        """Get the latest value published to this channel, or None if no value yet."""
        return self._latest

    def subscribe(self, callback: NamedCallable[[T, SpanContext | None], Coroutine[Any, Any, None]]) -> None:
        """Register a callback to be invoked for every message."""
        self._subscribers.append(callback)

    async def publish(self, value: T, span_context: SpanContext | None) -> None:
        """Publish a value to the channel.

        Args:
            value: The value to publish.
            span_context: Optional span context for OpenTelemetry context propagation.
        """
        self._latest = value
        self._has_value = True
        await asyncio.gather(*(subscriber(value, span_context) for subscriber in self._subscribers))


class ChannelPublisher[T]:
    """Publisher implementation that wraps a Channel."""

    def __init__(self, channel: Channel[T]) -> None:
        self._channel = channel

    async def publish(self, value: T, span_context: SpanContext | None = None) -> None:
        """Publish a value to the underlying channel."""
        await self._channel.publish(value, span_context)


@dataclass
class TaskInstance:
    """A running task instance with its associated channels and methods."""

    #: The name of task instance
    name: str
    #: The task instance
    task: Task
    #: The task class
    task_class: type[Task]
    #: The publishers to pass to the `on_start` method
    publishers_for_on_start: dict[str, ChannelPublisher[Any]] = field(default_factory=dict)


class SystemRunner:
    """Runs a system built with SystemBuilder.

    The runner:
    - Constructs task instances with their configs
    - Creates channels based on connections
    - Sets up timer loops for timer-based methods
    - Sets up callbacks for subscription-based methods
    """

    def __init__(
        self,
        builder: SystemBuilder,
        configs: Mapping[str, TaskConfig],
        context: dict[type[ContextProvider[Any]], Any],
        outputs: Mapping[str, NamedCallable[[Any], None]] | None = None,
        opentelemetry_attributes: Mapping[str, str] | None = None,
        io_loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        """Initialize the system runner.

        Args:
            builder: The SystemBuilder containing the task graph.
            configs: Mapping from task instance name to its config.
            outputs: Mapping from system output name to callback invoked on publish.
            context: Dictionary mapping context provider types to their initial values.
            opentelemetry_attributes: Additional telemetry attributes for the runner and its tasks.
            io_loop: Event loop used for IO. If not provided, a new loop is created.
        """
        self._builder = builder
        self._configs = configs
        self._tasks: dict[str, TaskInstance] = {}
        self._channels: dict[str, Channel[Any]] = {}
        self._system_output_channel_map: dict[str, list[str]] = {}
        self._outputs = dict(outputs) if outputs is not None else {}
        self._context_values: dict[type[ContextProvider[Any]], Any] = context
        self._opentelemetry_attributes = dict(opentelemetry_attributes or {})
        self._timer_tasks: list[asyncio.Task[None]] = []
        self._running = False
        self._run_completion_future: asyncio.Future[None] | None = None
        self.tracer = get_tracer(attributes=self._opentelemetry_attributes)
        self.io_loop = io_loop or asyncio.new_event_loop()
        if io_loop is None:
            self.io_loop.set_debug(True)

        # Build mappings for channel routing
        # Maps (task_name, channel_name) -> internal channel name
        self._input_channel_map: dict[tuple[str, str], list[str]] = {}
        self._output_channel_map: dict[tuple[str, str], str] = {}

        self._create_channels()
        self._construct_tasks()
        self._set_up_method_execution()
        self._set_up_output_callbacks()

    async def publish_system_input(self, name: str, value: Any) -> None:  # noqa: ANN401
        """Publish a value to a system input channel."""
        channel_name = f"system_input.{name}"
        if channel_name not in self._channels:
            raise ValueError(f"System input '{name}' not found")

        await self._channels[channel_name].publish(value, span_context=None)

    def get_context_value(self, key: type[ContextProvider]) -> Any:  # noqa: ANN401
        """Get a context value by key."""
        if key not in self._context_values:
            raise KeyError(f"Context '{key}' not found - was it provided when building the system?")
        return self._context_values[key]

    def set_context_value(self, key: type[ContextProvider], value: Any) -> None:  # noqa: ANN401
        """Set a context value by key."""
        if key not in self._context_values:
            raise KeyError(f"Context '{key}' not found - was it provided when building the system?")
        self._context_values[key] = value

    async def start(self) -> None:
        """Start the system runner on the current event loop."""
        if self._running:
            raise RuntimeError("SystemRunner is already running.")
        if self.io_loop is not asyncio.get_running_loop():
            raise RuntimeError("SystemRunner.start_async must run on its configured io_loop.")
        _set_current_runner(self)
        await self._set_up_system()

    async def run(self) -> None:
        """Start the system runner and block until stopped."""
        await self.start()
        self._run_completion_future = self.io_loop.create_future()
        try:
            await self._run_completion_future
        finally:
            self._run_completion_future = None

    async def stop(self) -> None:
        """Stop the system runner on the current event loop."""
        if not self._running:
            raise RuntimeError("SystemRunner is not running.")
        if self.io_loop is not asyncio.get_running_loop():
            raise RuntimeError("SystemRunner.stop_async must run on its configured io_loop.")
        await self._stop_system()
        if self._run_completion_future is not None and not self._run_completion_future.done():
            self._run_completion_future.set_result(None)

    def _create_channels(self) -> None:
        """Create channels based on connections."""
        channel_counter = 0

        for connection in self._builder.get_connections():
            # Generate a unique channel name
            if isinstance(connection.source, TaskOutputHandle):
                channel_name = f"{connection.source.task_name}.{connection.source.channel_name}"
            else:
                channel_name = f"system_input.{connection.source.name}"

            # Create channel if it doesn't exist
            if channel_name not in self._channels:
                self._channels[channel_name] = Channel(channel_name)
                channel_counter += 1

            # Map outputs to channels
            if isinstance(connection.source, TaskOutputHandle):
                key = (connection.source.task_name, connection.source.channel_name)
                self._output_channel_map[key] = channel_name

            # Map inputs to channels
            if isinstance(connection.sink, TaskInputHandle):
                key = (connection.sink.task_name, connection.sink.channel_name)
                if key not in self._input_channel_map:
                    self._input_channel_map[key] = []
                self._input_channel_map[key].append(channel_name)
            elif isinstance(connection.sink, SystemOutputHandle):
                if connection.sink.name not in self._system_output_channel_map:
                    self._system_output_channel_map[connection.sink.name] = []
                self._system_output_channel_map[connection.sink.name].append(channel_name)

    def _get_channel_for_output(self, task_name: str, channel_name: str) -> Channel[Any]:
        """Get the channel for a task's output."""
        key = (task_name, channel_name)
        if key not in self._output_channel_map:
            # Create a channel for unconnected outputs
            internal_name = f"{task_name}.{channel_name}"
            if internal_name not in self._channels:
                self._channels[internal_name] = Channel(internal_name)
            self._output_channel_map[key] = internal_name
        return self._channels[self._output_channel_map[key]]

    def _get_channels_for_input(self, task_name: str, channel_name: str) -> list[Channel[Any]]:
        """Get the channels for a task's input."""
        key = (task_name, channel_name)
        if key not in self._input_channel_map:
            return []
        return [self._channels[name] for name in self._input_channel_map[key]]

    def _construct_tasks(self) -> None:
        """Construct all task instances."""
        task_list = self._builder.get_tasks()
        task_names = frozenset(name for name, _ in task_list)
        config_names = frozenset(self._configs.keys())

        if extra_configs := config_names - task_names:
            raise ValueError(f"Configs provided for unknown tasks: {', '.join(extra_configs)}")

        for task_name, task_class in task_list:
            config = self._configs.get(task_name)
            if config is None:
                config = task_class.get_config_type()()

            publishers_for_on_start: dict[str, ChannelPublisher[Any]] = {
                name: ChannelPublisher(self._get_channel_for_output(task_name, name))
                for name in task_class.on_start_publishers
            }

            self._tasks[task_name] = TaskInstance(
                name=task_name,
                task=task_class(task_name, config, opentelemetry_attributes=self._opentelemetry_attributes),
                task_class=task_class,
                publishers_for_on_start=publishers_for_on_start,
            )

    def _set_up_method_execution(self) -> None:
        """Set up execution for all task methods."""
        for task_instance in self._tasks.values():
            # Find all task methods
            for method, channel_data in task_instance.task_class.get_task_methods():
                match channel_data.method_trigger:
                    case MethodSubscriptionTrigger(subscription_name):
                        self._set_up_subscription_method(task_instance, method, channel_data, subscription_name)

    def _set_up_output_callbacks(self) -> None:
        """Subscribe callbacks for system outputs."""
        for output_name, default_callback in self._outputs.items():
            channel_names = self._system_output_channel_map.get(output_name)
            if not channel_names:
                raise ValueError(f"System output '{output_name}' not found")

            async def on_message(
                value: Any,  # noqa: ANN401
                span_context: SpanContext | None,  # noqa: ARG001
                callback: NamedCallable[[Any], None] = default_callback,
            ) -> None:
                callback(value)

            for channel_name in channel_names:
                self._channels[channel_name].subscribe(on_message)

    def _build_timer_loop(
        self,
        task_instance: TaskInstance,
        method: NamedCallable[..., Coroutine[Any, Any, Any]],
        channel_data: MethodChannelData,
        timer_name: str,
    ) -> NamedCallable[[], Coroutine[Any, Any, None]]:
        """Build a timer loop coroutine for a timer-based method."""
        # Get the timer interval from config
        config = task_instance.task.config
        interval: timedelta = getattr(config, timer_name)

        async def timer_loop() -> None:
            previous_time_monotonic = self.io_loop.time()
            while self._running:
                await asyncio.sleep(interval.total_seconds())

                # Check if all SubscribeLatest channels have values
                kwargs: dict[str, Any] = {}
                all_available = True

                for arg_name, sub_data in channel_data.subscriptions.items():
                    channels = self._get_channels_for_input(task_instance.name, sub_data.channel_name)
                    channel = next((c for c in channels if c.has_value()), None)
                    if channel is None:
                        task_instance.task.logger.debug(
                            "Skipping timer call to %s because %s has no value yet.",
                            method.__name__,
                            sub_data.channel_name,
                        )
                        all_available = False
                        break
                    kwargs[arg_name] = channel.get_latest()

                if not all_available:
                    continue

                # Add publishers if needed
                for arg_name, output_data in channel_data.outputs.items():
                    if arg_name == channel_data.return_output.channel_name if channel_data.return_output else False:
                        continue
                    channel = self._get_channel_for_output(task_instance.name, output_data.channel_name)
                    kwargs[arg_name] = ChannelPublisher(channel)

                # Compute elapsed time and add Timer argument
                current_time_monotonic = self.io_loop.time()
                elapsed_seconds = current_time_monotonic - previous_time_monotonic
                previous_time_monotonic = current_time_monotonic
                kwargs[timer_name] = Timer(timedelta(seconds=elapsed_seconds))

                # Call the method
                if channel_data.instrument:
                    make_span = task_instance.task.tracer.start_as_current_span(method.__qualname__)
                else:
                    make_span = contextlib.nullcontext()

                with make_span as span:
                    try:
                        result = await method(task_instance.task, **kwargs)
                    except Exception:
                        task_instance.task.logger.exception("Error in %s", method.__name__)
                        raise

                    if span is not None:
                        span_context = span.get_span_context()
                        span.set_status(trace.status.Status(trace.status.StatusCode.OK))
                    else:
                        span_context = None

                # Publish return value if method has PublishTo
                if channel_data.return_output is not None and result is not None:
                    output_channel = self._get_channel_for_output(
                        task_instance.name, channel_data.return_output.channel_name
                    )
                    await output_channel.publish(result, span_context=span_context)

        return timer_loop

    def _set_up_subscription_method(
        self,
        task_instance: TaskInstance,
        method: NamedCallable[..., Coroutine[Any, Any, Any]],
        channel_data: MethodChannelData,
        subscription_name: str,
    ) -> None:
        """Set up a subscription-based method execution."""
        trigger_channels = self._get_channels_for_input(task_instance.name, subscription_name)

        if channel_data.instrument:
            # Normal span instrumentation
            def make_span(span_context: SpanContext | None) -> Any:  # noqa: ANN401
                return task_instance.task.tracer.start_as_current_span(
                    method.__qualname__,
                    links=[trace.Link(span_context)] if span_context is not None else [],
                )
        else:
            # No instrumentation
            def make_span(span_context: SpanContext | None) -> Any:  # noqa: ANN401, ARG001
                return contextlib.nullcontext()

        if not trigger_channels or subscription_name is None:
            return  # No trigger channels connected

        async def on_message(value: Any, span_context: SpanContext | None) -> None:  # noqa: ANN401
            # Build kwargs for the method call
            kwargs: dict[str, Any] = {subscription_name: value}
            all_available = True

            # Get latest values for SubscribeLatest arguments
            for arg_name, sub_data in channel_data.subscriptions.items():
                if arg_name == subscription_name:
                    continue  # Already have this value
                channels = self._get_channels_for_input(task_instance.name, sub_data.channel_name)
                channel = next((c for c in channels if c.has_value()), None) if channels else None
                match sub_data.subscription_type:
                    case SubscriptionType.EVERY_MESSAGE:
                        continue  # Not needed for EVERY_MESSAGE subscriptions
                    case SubscriptionType.LATEST_MESSAGE_OPTIONAL:
                        if not channels:
                            task_instance.task.logger.debug(
                                "Skipping call to %s because %s is not connected.",
                                method.__name__,
                                sub_data.channel_name,
                            )
                            all_available = False
                            break
                        kwargs[arg_name] = channel.get_latest() if channel else None
                    case SubscriptionType.LATEST_MESSAGE:
                        if channel is None:
                            task_instance.task.logger.debug(
                                "Skipping call to %s because %s has no value yet.",
                                method.__name__,
                                sub_data.channel_name,
                            )
                            all_available = False
                            break
                        kwargs[arg_name] = channel.get_latest()

            if not all_available:
                return  # Skip if not all latest values available

            # Add publishers if needed
            for arg_name, output_data in channel_data.outputs.items():
                if channel_data.return_output and arg_name == channel_data.return_output.channel_name:
                    continue
                channel = self._get_channel_for_output(task_instance.name, output_data.channel_name)
                kwargs[arg_name] = ChannelPublisher(channel)

            # Call the method
            with make_span(span_context) as span:
                result = await method(task_instance.task, **kwargs)
                if span is not None:
                    span_context = span.get_span_context()
                    span.set_status(trace.status.Status(trace.status.StatusCode.OK))
                else:
                    span_context = None

                # Publish return value if method has PublishTo
                if channel_data.return_output is not None and result is not None:
                    output_channel = self._get_channel_for_output(
                        task_instance.name, channel_data.return_output.channel_name
                    )
                    await output_channel.publish(result, span_context=span_context)

        for trigger_channel in trigger_channels:
            trigger_channel.subscribe(on_message)

    def _start_timer_loops(self) -> None:
        """Start all timer loops once the system is running."""
        for task_instance in self._tasks.values():
            for method, channel_data in task_instance.task_class.get_task_methods():
                match channel_data.method_trigger:
                    case MethodTimerTrigger(timer_name):
                        timer_loop = self._build_timer_loop(task_instance, method, channel_data, timer_name)
                        self._timer_tasks.append(self.io_loop.create_task(timer_loop()))

    async def _set_up_system(self) -> None:
        """Set up tasks and timer loops for a running system."""
        with self.tracer.start_span("System Start"):
            await asyncio.gather(
                *(
                    task_instance.task.on_start(**task_instance.publishers_for_on_start)  # type: ignore[call-non-callable]
                    for task_instance in self._tasks.values()
                    if hasattr(task_instance.task, "on_start")
                )
            )
            self._running = True
        self._start_timer_loops()

    async def _stop_system(self) -> None:
        """Stop tasks and timer loops for a running system."""
        self._running = False

        with self.tracer.start_as_current_span("System Stop"):
            for timer_task in self._timer_tasks:
                timer_task.cancel("Shutting down system runner")
                with contextlib.suppress(asyncio.CancelledError):
                    await timer_task
            self._timer_tasks.clear()

            async with asyncio.timeout(5.0):
                await asyncio.gather(*(task_instance.task.on_stop() for task_instance in self._tasks.values()))
