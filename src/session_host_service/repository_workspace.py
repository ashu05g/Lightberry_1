"""Git checkout and worktree management for session host subprocesses."""

import asyncio
import logging
import os
import re
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import opentelemetry.trace
import opentelemetry.trace.status

import session_host_service

_LOGGER = logging.getLogger(__name__)


class WorkspacePreparationError(Exception):
    """Raised when git checkout, pull, fetch, or worktree setup fails."""


#: Environment variable: absolute path to brains-server git root (optional).
REPOSITORY_ROOT_ENV: Final = "SESSION_HOST_BRAINS_SERVER_REPOSITORY_ROOT"

#: Session worktrees are stored under `<repo>/.session-host-worktrees/<session_id>/`.
_MANAGED_WORKTREES_DIR_NAME: Final = ".session-host-worktrees"

#: Unambiguous object id passed to `git worktree add` (7-40 hex chars).
_GIT_OBJECT_ID_PATTERN: Final = re.compile(r"^[0-9a-fA-F]{7,40}$")


def _pinned_version_rev_parse_candidates(version: str) -> tuple[str, ...]:
    """Return `git rev-parse` ref names to try for a session pin, in order.

    `git rev-parse --verify <name>^{commit}` only accepts that exact ref; unlike
    `git checkout <branch>`, it does not DWIM to `refs/remotes/origin/<branch>`.
    When the name looks like a plain branch (not `refs/...`, not `origin/...`, not an object id), also try `origin/<name>`
    after a fetch.
    """
    return (
        (version,)
        if version.startswith(("refs/", "origin/"))
        or version == "HEAD"
        or _GIT_OBJECT_ID_PATTERN.fullmatch(version) is not None
        else (version, f"origin/{version}")
    )


def _git_span_name(git_args: tuple[str, ...]) -> str:
    """Short span name for git (low-cardinality: subcommand only, not ref paths)."""
    if not git_args:
        return "git"
    match git_args[0]:
        case "rev-parse":
            return "git rev-parse"
        case "pull":
            return "git pull"
        case "fetch":
            return "git fetch"
        case "worktree":
            return f"git worktree {git_args[1]}" if len(git_args) > 1 else "git worktree"

        case other:
            return f"git {other}"


@dataclass(frozen=True, slots=True)
class _PreparedWorkspace:
    execution_root: Path
    worktree_path: Path | None


class SessionHostWorktreeManager:
    """Serializes git operations and owns the `.session-host-worktrees` directory."""

    def __init__(self, tracer: opentelemetry.trace.Tracer) -> None:
        self._tracer = tracer
        self._repository_root = Path(session_host_service.__file__).parent.parent.parent.resolve()
        self._git_lock = asyncio.Lock()

    @property
    def repository_root(self) -> Path:
        """Git root used for pull, fetch, and worktree commands."""
        return self._repository_root

    async def startup_prune(self) -> None:
        """Drop stale session worktrees and run `git worktree prune` (call once at process startup)."""
        await self._prune_managed_worktrees()

    @asynccontextmanager
    async def session_workspace(
        self,
        *,
        version: str | None,
        session_id: str,
    ) -> AsyncIterator[SessionRepositoryWorkspace]:
        """Prepare a checkout; remove a pinned worktree on exit unless removal is deferred.

        On exception, any worktree created for this session is removed. On normal exit, a pinned worktree is removed
        unless `defer_worktree_removal_until_process_exits` was called.
        """
        workspace: SessionRepositoryWorkspace | None = None
        try:
            async with self._git_lock:
                prepared = await self._prepare(version, session_id)
            workspace = SessionRepositoryWorkspace(
                _manager=self,
                execution_root=prepared.execution_root,
                worktree_path=prepared.worktree_path,
            )
            yield workspace
        finally:
            if (
                workspace is not None
                and workspace.worktree_path is not None
                and not workspace.skip_exit_worktree_removal
            ):
                await self.remove_managed_worktree(workspace.worktree_path)

    async def remove_managed_worktree(self, worktree_path: Path | None) -> None:
        """Remove a worktree created under the managed directory."""
        if worktree_path is None:
            return
        await self._remove_worktree_path(worktree_path)

    def schedule_remove_worktree_when_process_exits(
        self,
        process: asyncio.subprocess.Process,
        worktree_path: Path | None,
    ) -> None:
        """Remove the worktree in a background task after `process` exits."""
        if worktree_path is None:
            return
        path = worktree_path

        async def wait_and_remove() -> None:
            try:
                await process.wait()
            finally:
                try:
                    await self._remove_worktree_path(path)
                except Exception:
                    _LOGGER.exception("Failed to remove session worktree at %s", path)

        asyncio.create_task(wait_and_remove())

    async def _git_run_async(self, *git_args: str) -> tuple[int, str, str]:
        """Run `git -C <repo> ...` and return `(returncode, stdout, stderr)` as text."""
        args_tuple = tuple(git_args)
        with self._tracer.start_as_current_span(_git_span_name(args_tuple)) as span:
            span.set_attribute("git.args", " ".join(git_args))
            repository_root = os.fspath(self._repository_root)
            process = await asyncio.create_subprocess_exec(
                "git",
                "-C",
                repository_root,
                *git_args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_bytes, stderr_bytes = await process.communicate()
            stdout = stdout_bytes.decode(errors="replace")
            stderr = stderr_bytes.decode(errors="replace")
            returncode = process.returncode if process.returncode is not None else -1
            span.set_attribute("git.return_code", returncode)
            span.set_status(
                opentelemetry.trace.status.Status(
                    opentelemetry.trace.status.StatusCode.OK
                    if returncode == 0
                    else opentelemetry.trace.status.StatusCode.ERROR
                )
            )
            return returncode, stdout, stderr

    @staticmethod
    def _safe_session_directory_name(session_id: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "_", session_id)
        return cleaned[:200] if len(cleaned) > 200 else cleaned

    def _managed_worktrees_directory(self) -> Path:
        return self._repository_root / _MANAGED_WORKTREES_DIR_NAME

    async def _parse_registered_worktree_paths(self) -> set[Path]:
        returncode, stdout, stderr = await self._git_run_async("worktree", "list", "--porcelain")
        if returncode != 0:
            _LOGGER.warning(
                "git worktree list --porcelain failed: %s",
                (stderr or stdout).strip(),
            )
            return set()
        paths: set[Path] = set()
        for line in stdout.splitlines():
            if line.startswith("worktree "):
                _, _, path_part = line.partition(" ")
                paths.add(Path(path_part.strip()).resolve())
        return paths

    async def _prune_managed_worktrees(self) -> None:
        repository_root = self._repository_root
        if not (repository_root / ".git").exists():
            _LOGGER.debug("Skipping worktree prune: not a git repository at %s", repository_root)
            return

        prune_code, prune_out, prune_err = await self._git_run_async("worktree", "prune")
        if prune_code != 0:
            _LOGGER.warning(
                "git worktree prune failed: %s",
                (prune_err or prune_out).strip(),
            )

        managed_dir = self._managed_worktrees_directory()
        if not managed_dir.is_dir():
            return

        managed_dir_resolved = managed_dir.resolve()
        repository_root_resolved = repository_root.resolve()
        removed_git = 0
        for registered_path in await self._parse_registered_worktree_paths():
            if registered_path == repository_root_resolved:
                continue
            try:
                registered_path.relative_to(managed_dir_resolved)
            except ValueError:
                continue
            remove_code, remove_out, remove_err = await self._git_run_async(
                "worktree",
                "remove",
                "--force",
                os.fspath(registered_path),
            )
            if remove_code == 0:
                removed_git += 1
            else:
                _LOGGER.warning(
                    "git worktree remove failed for %s: %s",
                    registered_path,
                    (remove_err or remove_out).strip(),
                )

        removed_fs = 0
        for entry in list(managed_dir.iterdir()):
            if not entry.is_dir():
                continue
            try:
                await asyncio.to_thread(shutil.rmtree, entry)
                removed_fs += 1
            except OSError:
                _LOGGER.exception("Failed to remove leftover directory %s", entry)

        if removed_git or removed_fs:
            _LOGGER.info(
                "Session worktree startup prune: removed %d registered worktree(s), %d orphan dir(s)",
                removed_git,
                removed_fs,
            )

    async def _remove_worktree_path(self, worktree_path: Path) -> None:
        if not worktree_path.exists():
            return
        returncode, stdout, stderr = await self._git_run_async(
            "worktree",
            "remove",
            "--force",
            os.fspath(worktree_path),
        )
        if returncode != 0:
            _LOGGER.warning(
                "git worktree remove failed for %s: %s",
                worktree_path,
                (stderr or stdout).strip(),
            )

    async def _resolve_pinned_commit_oid(self, version: str) -> str:
        """Resolve a pin string to a full commit object id for `git worktree add --detach`."""

        async def try_resolve() -> str | None:
            for candidate in _pinned_version_rev_parse_candidates(version):
                code, out, _ = await self._git_run_async(
                    "rev-parse",
                    "--verify",
                    f"{candidate}^{{commit}}",
                )
                if code == 0:
                    return out.strip()
            return None

        if (oid := await try_resolve()) is not None:
            return oid
        _LOGGER.info("Ref %r not found locally; fetching from origin", version)
        fetch_code, fetch_out, fetch_err = await self._git_run_async("fetch", "--tags", "origin")
        if fetch_code != 0:
            msg = (fetch_err or fetch_out or "git fetch failed").strip()
            raise WorkspacePreparationError(msg)
        if (oid := await try_resolve()) is not None:
            return oid
        raise WorkspacePreparationError(f"Unknown git ref {version!r}")

    async def _prepare(self, version: str | None, session_id: str) -> _PreparedWorkspace:
        repository_root = self._repository_root.resolve()
        if not (repository_root / ".git").exists():
            msg = f"Not a git repository: {repository_root}"
            raise WorkspacePreparationError(msg)

        if version is None:
            head_code, head_out, head_err = await self._git_run_async("rev-parse", "--abbrev-ref", "HEAD")
            if head_code != 0:
                detail = (head_err or head_out or "git rev-parse failed").strip()
                raise WorkspacePreparationError(detail)
            branch_name = head_out.strip()
            if branch_name == "HEAD":
                _LOGGER.warning(
                    "Repository at %s is in detached HEAD; skipping git pull",
                    repository_root,
                )
            else:
                pull_code, pull_out, pull_err = await self._git_run_async("pull", "--ff-only")
                if pull_code != 0:
                    detail = (pull_err or pull_out or "git pull failed").strip()
                    raise WorkspacePreparationError(detail)
            return _PreparedWorkspace(execution_root=repository_root, worktree_path=None)

        commit_oid = await self._resolve_pinned_commit_oid(version)
        worktrees_parent = self._managed_worktrees_directory()
        worktrees_parent.mkdir(parents=True, exist_ok=True)
        worktree_path = worktrees_parent / self._safe_session_directory_name(session_id)
        if worktree_path.exists():
            await self._remove_worktree_path(worktree_path)
        add_code, add_out, add_err = await self._git_run_async(
            "worktree",
            "add",
            "--detach",
            os.fspath(worktree_path),
            commit_oid,
        )
        if add_code != 0:
            detail = (add_err or add_out or "git worktree add failed").strip()
            raise WorkspacePreparationError(detail)
        resolved_path = worktree_path.resolve()
        return _PreparedWorkspace(execution_root=resolved_path, worktree_path=resolved_path)


@dataclass(slots=True)
class SessionRepositoryWorkspace:
    """Filesystem layout for one session subprocess (main checkout or a detached worktree)."""

    _manager: SessionHostWorktreeManager
    execution_root: Path
    worktree_path: Path | None
    #: When true, `session_workspace` context exit does not remove the worktree (session still running).
    _skip_exit_worktree_removal: bool = False

    @property
    def skip_exit_worktree_removal(self) -> bool:
        """Whether context exit should leave the worktree in place."""
        return self._skip_exit_worktree_removal

    def defer_worktree_removal_until_process_exits(self, process: asyncio.subprocess.Process) -> None:
        """Keep the worktree until `process` exits; skip automatic removal when the context exits."""
        if self.worktree_path is None:
            return
        self._skip_exit_worktree_removal = True
        self._manager.schedule_remove_worktree_when_process_exits(process, self.worktree_path)
