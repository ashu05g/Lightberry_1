"""User-facing error handling for DB CLI commands."""

from collections.abc import Sequence
from dataclasses import dataclass

from rich.console import Console
from rich.panel import Panel

_CONSOLE = Console()


@dataclass
class UserFacingError(Exception):
    """A predictable CLI error with optional actionable hints."""

    message: str
    hints: Sequence[str] = ()


def print_user_facing_error(error: UserFacingError) -> None:
    """Render a user-facing DB CLI error."""
    if error.hints:
        hints = "\n".join(f"- {hint}" for hint in error.hints)
        body = f"{error.message}\n\nTry:\n{hints}"
    else:
        body = error.message
    _CONSOLE.print(Panel(body, title="Database Command Failed", border_style="red"))
