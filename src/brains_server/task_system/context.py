"""Context providers for task-scoped state."""

import threading
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from brains_server.task_system.system import SystemRunner

T = TypeVar("T")

#: Thread-local storage for the current SystemRunner.
_thread_local = threading.local()


def _set_current_runner(runner: SystemRunner | None) -> None:
    """Set the current runner for this thread."""
    _thread_local.runner = runner


def _get_current_runner() -> SystemRunner | None:
    """Get the current runner for this thread."""
    return getattr(_thread_local, "runner", None)


class ContextProvider[T]:
    """Base class for context providers.

    Subclass to create typed context that is scoped to a TaskRunner. Each subclass stores its value in the current
    runner, so different providers are independent and different runners are isolated.

    Examples:
        >>> class SessionId(ContextProvider[str]):
        ...     '''Context provider for session ID.'''
    """

    def __init__(self, value: T) -> None:
        self._initial_value = value

    @classmethod
    def get(cls) -> T:
        """Get the current context value."""
        runner = _get_current_runner()
        if runner is None:
            raise RuntimeError("No active SystemRunner - context is only available inside a running system")
        return runner.get_context_value(cls)

    @classmethod
    def set(cls, value: T) -> None:
        """Set the context value for the current runner."""
        runner = _get_current_runner()
        if runner is None:
            raise RuntimeError("No active SystemRunner - context is only available inside a running system")
        runner.set_context_value(cls, value)
