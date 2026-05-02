"""Track subprocess-backed sessions on this host."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass


class SessionCreateSlotBusyError(Exception):
    """Raised when a session ID is already reserved or has a live subprocess."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        super().__init__(session_id)


@dataclass
class SessionCreateSlot:
    """Holds the subprocess to register when session creation completes successfully."""

    running_process: asyncio.subprocess.Process | None = None

    def set_running_process(self, process: asyncio.subprocess.Process | None) -> None:
        """Record the live session process (or `None` if creation failed)."""
        self.running_process = process


class SessionRegistry:
    """Maps session IDs to running subprocesses."""

    def __init__(self) -> None:
        self._sessions: dict[str, asyncio.subprocess.Process] = {}
        self._reserved: set[str] = set()
        self._lock = asyncio.Lock()

    def _prune_dead_unlocked(self) -> None:
        dead = [sid for sid, proc in self._sessions.items() if proc.returncode is not None]
        for sid in dead:
            del self._sessions[sid]

    @asynccontextmanager
    async def reserved_session_create(self, session_id: str) -> AsyncIterator[SessionCreateSlot]:
        """Reserve `session_id` for the duration of the block; register a process on success.

        Raises:
            SessionCreateSlotBusy: If the ID is already reserved or a live subprocess exists.
        """
        async with self._lock:
            self._prune_dead_unlocked()
            if session_id in self._reserved:
                raise SessionCreateSlotBusyError(session_id)
            proc = self._sessions.get(session_id)
            if proc is not None and proc.returncode is None:
                raise SessionCreateSlotBusyError(session_id)
            self._reserved.add(session_id)

        slot = SessionCreateSlot()
        try:
            yield slot
        finally:
            async with self._lock:
                self._reserved.discard(session_id)
                if slot.running_process is not None:
                    self._sessions[session_id] = slot.running_process

    async def list_live_session_ids(self) -> list[str]:
        """Return IDs of sessions whose subprocess has not exited."""
        async with self._lock:
            self._prune_dead_unlocked()
            return [sid for sid, proc in self._sessions.items() if proc.returncode is None]
