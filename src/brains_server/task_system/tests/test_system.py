import asyncio
from collections.abc import Mapping
from typing import Any, Literal

import pytest

from brains_server.task_system.system import SystemBuilder
from brains_server.task_system.task import PublishTo, Subscribe, SubscribeLatest, Task, TaskConfig


class Incrementer(Task):
    async def add_one(self, input_data: Subscribe[int]) -> PublishTo[int, Literal["plus_one"]]:
        return input_data + 1


class MultiplierConfig(TaskConfig):
    param: int


class Multiplier(Task):
    config: MultiplierConfig

    async def multiply(self, input_data: Subscribe[int]) -> PublishTo[int, Literal["multiplied"]]:
        return input_data * self.config.param


class Subtractor(Task):
    async def subtract(self, x: Subscribe[int], y: SubscribeLatest[int]) -> PublishTo[int, Literal["subtracted"]]:
        return x - y


def test_system_builder_no_duplicates() -> None:
    """Test that adding multiple tasks with the same name raises a ValueError."""
    system = SystemBuilder()
    system.add_task("task_a", Incrementer)
    with pytest.raises(ValueError, match="Task with name task_a already exists"):
        system.add_task("task_a", Multiplier)


@pytest.mark.asyncio
async def test_system_builder() -> None:
    """Test the declarative system builder DSL."""
    system = SystemBuilder()
    left_input = system.input("left")
    right_input = system.input("right")

    increment = system.add_task("increment", Incrementer)
    assert increment.task_class is Incrementer
    multiply = system.add_task("multiply", Multiplier)
    assert multiply.task_class is Multiplier
    subtract = system.add_task("subtract", Subtractor)
    assert subtract.task_class is Subtractor

    # Connect inputs and outputs
    left_input.send_to(increment.input_data)
    increment.plus_one.send_to(subtract.x)

    right_input.send_to(multiply.input_data)
    multiply.multiplied.send_to(subtract.y)

    # Verify system inputs and outputs have inferred types
    assert system.get_system_inputs() == {"left": int, "right": int}

    # Verify connections were recorded
    assert len(system.get_connections()) == 4

    system_runner = system.build(
        {"multiply": MultiplierConfig(param=3), "increment": TaskConfig(), "subtract": TaskConfig()},
        io_loop=asyncio.get_running_loop(),
    )
    await system_runner.start()
    await system_runner.stop()


def test_type_mismatch_raises_error() -> None:
    """Test that connecting incompatible types raises an error."""

    class StringTask(Task):
        async def process(self, input_data: Subscribe[str]) -> PublishTo[str, Literal["output"]]:
            return input_data.upper()

    system = SystemBuilder()
    increment = system.add_task("increment", Incrementer)
    string_task = system.add_task("string_task", StringTask)

    with pytest.raises(TypeError, match="Type mismatch"):
        increment.plus_one.send_to(string_task.input_data)


def test_subtype_connection_allowed() -> None:
    """Test that a subtype can connect to a parent type."""

    class Animal:
        pass

    class Dog(Animal):
        pass

    class AnimalProcessor(Task):
        async def process(self, animal: Subscribe[Animal]) -> PublishTo[Animal, Literal["processed"]]:
            return animal

    class DogProducer(Task):
        async def produce(self, trigger: Subscribe[int]) -> PublishTo[Dog, Literal["dog"]]:
            return Dog()

    system = SystemBuilder()
    producer = system.add_task("producer", DogProducer)
    processor = system.add_task("processor", AnimalProcessor)

    # Dog -> Animal should work (Dog is subtype of Animal)
    producer.dog.send_to(processor.animal)

    assert len(system.get_connections()) == 1


def test_invalid_channel_access() -> None:
    """Test that accessing non-existent channels raises AttributeError."""
    system = SystemBuilder()
    increment = system.add_task("increment", Incrementer)

    with pytest.raises(AttributeError, match="has no channel 'nonexistent'"):
        _ = increment.nonexistent


def test_task_list() -> None:
    system = SystemBuilder()
    system.add_task("increment", Incrementer)
    system.add_task("multiply", Multiplier)
    system.add_task("subtract", Subtractor)

    assert system.get_tasks() == [("increment", Incrementer), ("multiply", Multiplier), ("subtract", Subtractor)]


def test_find_unconnected_input_channels() -> None:
    system = SystemBuilder()
    left_input = system.input("left")

    subtract = system.add_task("subtract", Subtractor)
    left_input.send_to(subtract.x)

    unconnected = system.find_unconnected_input_channels()
    assert [(h.task_name, h.channel_name) for h in unconnected] == [("subtract", "y")]


@pytest.mark.asyncio
async def test_system_output_callback() -> None:
    class Echo(Task):
        async def echo(self, input_data: Subscribe[int]) -> PublishTo[int, Literal["out"]]:
            return input_data

    system = SystemBuilder()
    system_input = system.input("input")
    system_output = system.output("output")

    echo = system.add_task("echo", Echo)
    system_input.send_to(echo.input_data)
    echo.out.send_to(system_output)

    captured: list[Any] = []

    def capture(value: Any) -> None:
        captured.append(value)

    runner = system.build({"echo": TaskConfig()}, outputs={"output": capture}, io_loop=asyncio.get_running_loop())
    await runner.start()
    await runner.publish_system_input("input", 42)
    await asyncio.sleep(0.1)
    await runner.stop()
    assert captured == [42]


@pytest.mark.asyncio
async def test_multiple_publishers_to_system_output() -> None:
    """Test that multiple task outputs can publish to the same system output."""

    class ProducerA(Task):
        async def produce(self, trigger: Subscribe[int]) -> PublishTo[int, Literal["out"]]:
            return trigger * 10

    class ProducerB(Task):
        async def produce(self, trigger: Subscribe[int]) -> PublishTo[int, Literal["out"]]:
            return trigger * 100

    system = SystemBuilder()
    input_a = system.input("input_a")
    input_b = system.input("input_b")
    system_output = system.output("output")

    producer_a = system.add_task("producer_a", ProducerA)
    producer_b = system.add_task("producer_b", ProducerB)

    input_a.send_to(producer_a.trigger)
    input_b.send_to(producer_b.trigger)
    producer_a.out.send_to(system_output)
    producer_b.out.send_to(system_output)

    captured: list[int] = []

    def capture(value: int) -> None:
        captured.append(value)

    runner = system.build(
        {"producer_a": TaskConfig(), "producer_b": TaskConfig()},
        outputs={"output": capture},
        io_loop=asyncio.get_running_loop(),
    )
    await runner.start()

    # Trigger producer_a with input 5 -> should output 50
    await runner.publish_system_input("input_a", 5)
    await asyncio.sleep(0.1)

    # Trigger producer_b with input 3 -> should output 300
    await runner.publish_system_input("input_b", 3)
    await asyncio.sleep(0.1)

    await runner.stop()

    assert 50 in captured, f"Expected 50 from producer_a, got {captured}"
    assert 300 in captured, f"Expected 300 from producer_b, got {captured}"


@pytest.mark.asyncio
async def test_multiple_publishers_to_task_input() -> None:
    """Test that multiple task outputs can publish to the same task input."""

    class ProducerA(Task):
        async def produce(self, trigger: Subscribe[int]) -> PublishTo[int, Literal["out"]]:
            return trigger * 10

    class ProducerB(Task):
        async def produce(self, trigger: Subscribe[int]) -> PublishTo[int, Literal["out"]]:
            return trigger * 100

    class Consumer(Task):
        def __init__(
            self, name: str, config: TaskConfig, opentelemetry_attributes: Mapping[str, str] | None = None
        ) -> None:
            super().__init__(name, config, opentelemetry_attributes=opentelemetry_attributes)
            self.received: list[int] = []

        async def consume(self, value: Subscribe[int]) -> None:
            self.received.append(value)

    system = SystemBuilder()
    input_a = system.input("input_a")
    input_b = system.input("input_b")

    producer_a = system.add_task("producer_a", ProducerA)
    producer_b = system.add_task("producer_b", ProducerB)
    consumer = system.add_task("consumer", Consumer)

    input_a.send_to(producer_a.trigger)
    input_b.send_to(producer_b.trigger)
    # Both producers send to the same consumer input
    producer_a.out.send_to(consumer.value)
    producer_b.out.send_to(consumer.value)

    runner = system.build(
        {"producer_a": TaskConfig(), "producer_b": TaskConfig(), "consumer": TaskConfig()},
        outputs={},
        io_loop=asyncio.get_running_loop(),
    )
    await runner.start()

    # Trigger producer_a with input 5 -> should output 50
    await runner.publish_system_input("input_a", 5)
    await asyncio.sleep(0.1)

    # Trigger producer_b with input 3 -> should output 300
    await runner.publish_system_input("input_b", 3)
    await asyncio.sleep(0.1)

    await runner.stop()

    consumer_task = runner._tasks["consumer"].task
    assert isinstance(consumer_task, Consumer)
    assert 50 in consumer_task.received, f"Expected 50, got {consumer_task.received}"
    assert 300 in consumer_task.received, f"Expected 300, got {consumer_task.received}"


def test_opentelemetry_attributes_propagate_to_task_instances() -> None:
    """Test that system telemetry attributes are included in task telemetry attributes."""

    class TracedTask(Task):
        async def process(self, trigger: Subscribe[int]) -> None:
            del trigger

    system = SystemBuilder()
    system.input("trigger").send_to(system.add_task("traced", TracedTask).trigger)

    runner = system.build({}, opentelemetry_attributes={"session.id": "sess_test"})

    assert runner._tasks["traced"].task.opentelemetry_attributes == {
        "lightberry.task": "TracedTask",
        "lightberry.task_instance": "traced",
        "session.id": "sess_test",
    }
