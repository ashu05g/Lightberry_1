# Task system

## Overview

### Task

A task is a class that contains multiple methods that can be invoked either on a timer or when new data is available on an input channel.

Tasks can expose a `config` member that is a subclass of `TaskConfig` to define configuration parameters for the task.

Tasks can also expose a `state` member that to define the persistent state for the task.
The state is designed to be persisted and logged, so that tasks can be resumed after a restart or resimulated.
For example a Web Socket would be stored directly in `self`, but a counter would be stored in `self.state`.

Instead of defining a constructor, tasks define `on_start` and `on_stop` methods that are invoked when the task is started and stopped respectively. If you need dynamic publishers - for example to pass to a different thread - you can create them in `on_start`.

#### Publishers

A task method can return a `PublishTo` object to publish exactly one message to an output channel:

```python
from brains_server.task_system.task import PublishTo
# ...
    async def my_method(self, tick: Timer) -> PublishTo[int, Literal["output_channel"]]:
        """Publish an integer to the output channel."""
        return 123
```

To publish a variable number of messages you take `Publisher` arguments. `on_start` can also request `Publisher`s to publish messages from outside of task methods:

**NOTE**: Downstream subscribers will be invoked immediately when `publish` is called. This is designed to make tracing easier.

```python
from brains_server.task_system.task import Publisher
# ...
    async def on_start(self, tick: Timer, publisher: Publisher[int, Literal["output_channel"]]) -> None
        """Publish messages from on_start."""
        for i in range(1, 4):
            await publisher.publish(i)
```

#### Subscribers

A task method that takes a `Subscribe` argument is invoked every time a message is published to the attached channel.
A task method can have exactly one `Subscribe` or exactly one `Timer` argument.

To get the latest data from channels you can has as many `SubscribeLatest` arguments as you want. If the data is optional and may not have been published yet, you can use `SubscribeOptional`.

```python
from brains_server.task_system.task import Subscribe, SubscribeLatest, SubscribeOptional
# ...
    async def my_method(self,
        input: Subscribe[int],
        another_input: SubscribeLatest[str],
        optional_input: SubscribeOptional[float],
    ) -> None:
        """This method is invoked when a new integer is published to `input`."""
        self.logger.info("`my_method` was called because it received input: %d", input)
        self.logger.info("The another_input is: %s", another_input)
        if optional_input is not None:
            self.logger.info("The optional float input is: %f", optional_input)
        else:
            self.logger.info("No optional float input has been published yet.")
```

#### Timers

You can set up a task method to be called at a fixed interval by taking a `Timer` argument. There must be a configuration parameter in the task's `config` with a matching name that specifies how often the method should be called.

```python
from brains_server.task_system.task import Timer

class MyTaskConfig(TaskConfig):
    """Configuration for MyTask."""
    #: The time interval for `my_method` to run at.
    tick: timedelta

# ...
    async def my_method(self, tick: Timer, input: SubscribeLatest[str]) -> None:
        """This method is called at a fixed interval."""
        self.logger.info("`my_method` was last called %f seconds ago", tick.total_seconds())
        self.logger.info("The latest input is: %s", input)
```

#### Example

```python
import dataclasses
from datetime import timedelta
from typing import Literal

from brains_server.task_system.task import Task, TaskConfig, State, Subscribe, PublishTo

class MyTaskConfig(TaskConfig):
    """Configuration for MyTask."""
    #: The time interval for `publish` to run at.
    tick: timedelta

@dataclasses.dataclass
class MyTaskState:
    """State for MyTask."""
    #: The accumulated value.
    accumulated_value: int

class MyTask(Task):
    """A simple task with no configuration or state."""
    #: The configuration and state types for this task.
    config: MyTaskConfig
    #: The state type for this task.
    state: MyTaskState

    async def on_start(self) -> None:
        """This method is called when the task starts."""
        self.logger.debug("Started MyTask with config %s and initial state %s", self.config, self.state)
        self._value_counter = self.meter.create_counter(name="value_metric", description="An example metric")

    async def on_stop(self) -> None:
        """This method is called when the task stops."""
        self.logger.debug("Stopped MyTask with final state %s", self.state)

    async def increment(self, input: Subscribe[int]) -> None:
        """Add to the accumulated value."""
        self.state.accumulated_value += input
        self._value_counter.add(input)

    async def publish(self, tick: Timer) -> PublishTo[int, Literal["result"]]:
        """Publish the accumulated value.

        The return value will be published to the "result" output channel.
        """
        return self.state.accumulated_value
```

### System

A system is a collection of tasks wired together and configured. It is built with a `SystemBuilder` and run with a `SystemRunner`.

#### Inputs and outputs

For the system to interact with the outside world, it can declare input and output channels. An input channel allows data to be injected into the system from outside, and an output channel allows data to be extracted from the system to the outside.

To define an input or output channel, use the `input` and `output` methods on the `SystemBuilder`.
To publish an input to the system from outside, use the `publish_system_input` method on the `SystemRunner`.
The outputs can be handled by passing a callback function when building the system with `SystemBuilder.build`.

#### Task instances

A task instance is just what it sounds like - an instance of a task within a system. Each task instance has its own configuration and state. You can have multiple instances of the same task class within a system.

#### Wiring channels

Channels have a `.send_to` method that allows you to connect them to other channels. When data is published to a channel, it is immediately sent to all connected channels, invoking any subscribed task methods.

#### Example

A task system is composed of multiple tasks connected together.

```python
import asyncio
from brains_server.task_system.system import SystemBuilder

system_builder = SystemBuilder()

# Declare an input from outside the system to inject data into the system.
an_input = system_builder.input("an_input")
# Declare an output from the system to extract data from the system.
an_output = system_builder.output("an_output")

# Create task instances
a_task = system_builder.add_task("a_task", Task1)
b_task = system_builder.add_task("b_task", Task2)

# Wire the channels together
an_input.send_to(a_task.input)
a_task.output.send_to(b_task.input)

# Now we can create a system instance
system_runner = system_builder.build(
    {
        "a_task": Task1Config(foo=1),
        "b_task": Task2Config(bar=2),
    },
    outputs={"an_output": lambda x: print("received an_output:", x)},
)

# Start the system
await system_runner.start()
# Publish an input
await system_runner.publish_system_input("an_input", 42)
# Stop the system
await system_runner.stop()
```

## Resimulation

Resimulation (sometimes called replay simulation or log sim) is a type of simulation where the system is replayed from a previous state.

For a concrete example, lets imagine I want to test my new "should I respond" system.

1. Assuming we have a live system, we would log all the inputs and outputs to disk. Intermittently we would log the state of each task to act as a sort of keyframe.
2. Select relevant logs to evaluate against and build an evaluation set.
3. Make a change to the "should I respond" system.
4. Now it's time to resimulate:
   1. Load the initial state of the system from the state we put in our logs.
   2. Replay the inputs from the logs through the system.
   3. Capture the outputs and compare them to the logged outputs.
