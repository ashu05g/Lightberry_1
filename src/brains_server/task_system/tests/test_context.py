"""Tests for context providers."""

import asyncio
from typing import Literal

from brains_server.task_system.context import ContextProvider
from brains_server.task_system.system import SystemBuilder
from brains_server.task_system.task import PublishTo, Subscribe, Task, TaskConfig


class SessionId(ContextProvider[str]):
    """Test context provider for session ID."""


class Counter(ContextProvider[int]):
    """Test context provider for a counter."""


async def test_context_provider_get_set() -> None:
    """Test that context providers can get and set values."""

    class ReaderTask(Task):
        async def read(self, trigger: Subscribe[int]) -> PublishTo[str, Literal["out"]]:
            return SessionId.get()

    system = SystemBuilder()
    sys_input = system.input("input")
    sys_output = system.output("output")
    task = system.add_task("reader", ReaderTask)

    sys_input.send_to(task.trigger)
    task.out.send_to(sys_output)

    captured: list[str] = []
    runner = system.build(
        {"reader": TaskConfig()},
        outputs={"output": captured.append},
        context={SessionId: "test-session-123"},
        io_loop=asyncio.get_running_loop(),
    )
    await runner.start()
    await runner.publish_system_input("input", 1)
    await asyncio.sleep(0.1)
    await runner.stop()

    assert captured == ["test-session-123"]


async def test_context_provider_mutation() -> None:
    """Test that context mutations are visible to subsequent calls."""

    class SetterTask(Task):
        async def process(self, trigger: Subscribe[int]) -> PublishTo[int, Literal["out"]]:
            Counter.set(Counter.get() + trigger)
            return Counter.get()

    system = SystemBuilder()
    sys_input = system.input("input")
    sys_output = system.output("output")
    task = system.add_task("setter", SetterTask)

    sys_input.send_to(task.trigger)
    task.out.send_to(sys_output)

    captured: list[int] = []
    runner = system.build(
        {"setter": TaskConfig()},
        outputs={"output": captured.append},
        context={Counter: 10},
        io_loop=asyncio.get_running_loop(),
    )
    await runner.start()

    # First call: 10 + 5 = 15
    await runner.publish_system_input("input", 5)
    await asyncio.sleep(0.1)

    # Second call: 15 + 3 = 18
    await runner.publish_system_input("input", 3)
    await asyncio.sleep(0.1)

    await runner.stop()

    assert captured == [15, 18]


async def test_context_isolation_between_runners() -> None:
    """Test that context is isolated between different runners."""

    class ReaderTask(Task):
        async def read(self, trigger: Subscribe[int]) -> PublishTo[str, Literal["out"]]:
            return SessionId.get()

    # Build two separate runners with different context values
    captured_1: list[str] = []
    captured_2: list[str] = []

    system1 = SystemBuilder()
    input1 = system1.input("input")
    output1 = system1.output("output")
    task1 = system1.add_task("reader", ReaderTask)
    input1.send_to(task1.trigger)
    task1.out.send_to(output1)

    system2 = SystemBuilder()
    input2 = system2.input("input")
    output2 = system2.output("output")
    task2 = system2.add_task("reader", ReaderTask)
    input2.send_to(task2.trigger)
    task2.out.send_to(output2)

    runner1 = system1.build(
        {"reader": TaskConfig()},
        outputs={"output": captured_1.append},
        context={SessionId: "runner-1"},
        io_loop=asyncio.get_running_loop(),
    )
    runner2 = system2.build(
        {"reader": TaskConfig()},
        outputs={"output": captured_2.append},
        context={SessionId: "runner-2"},
        io_loop=asyncio.get_running_loop(),
    )

    await runner1.start()
    await runner1.publish_system_input("input", 1)
    await asyncio.sleep(0.1)
    await runner1.stop()

    await runner2.start()
    await runner2.publish_system_input("input", 1)
    await asyncio.sleep(0.1)
    await runner2.stop()

    assert captured_1 == ["runner-1"]
    assert captured_2 == ["runner-2"]
