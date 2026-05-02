"""aiohttp application for the session host."""

import json
from typing import Any, Final

import aiohttp.web
from pydantic import ValidationError

from lightberry_service_utilities.aiohttp_service import BaseHttpService
from session_host_service.models import ListSessionsResponse, RunningSession, SessionHostCreateRequest
from session_host_service.repository_workspace import SessionHostWorktreeManager, WorkspacePreparationError
from session_host_service.session_registry import SessionCreateSlotBusyError, SessionRegistry
from session_host_service.subprocess_session import (
    spawn_standalone_srt_session,
    spawn_standalone_webrtc_session,
)

DEFAULT_OTEL_SERVICE_NAME: Final = "session-host-service"

#: Client-visible message when workspace/git setup fails (details are logged server-side only).
_OPAQUE_WORKSPACE_ERROR_MESSAGE: Final = "An error occurred in the session host."


class SessionHostService(BaseHttpService):
    """HTTP surface and session lifecycle for the session host process."""

    def __init__(self, app: aiohttp.web.Application) -> None:
        super().__init__(app, otel_service_name=DEFAULT_OTEL_SERVICE_NAME)
        self._registry = SessionRegistry()
        self._worktree_manager = SessionHostWorktreeManager(self._tracer)
        app.router.add_get("/list", self.handle_list)
        app.router.add_post("/create", self.handle_create)
        app.on_startup.append(self._prune_worktrees_on_startup)

    async def _prune_worktrees_on_startup(self, _app: aiohttp.web.Application) -> None:
        """Clear stale `.session-host-worktrees` entries before accepting traffic."""
        await self._worktree_manager.startup_prune()

    async def handle_list(self, _request: aiohttp.web.Request) -> aiohttp.web.Response:
        """List running session processes."""
        session_ids = await self._registry.list_live_session_ids()
        body = ListSessionsResponse(sessions=[RunningSession(session_id=sid) for sid in session_ids])
        return aiohttp.web.json_response(body.model_dump())

    async def handle_create(self, request: aiohttp.web.Request) -> aiohttp.web.Response:
        """Spawn a session subprocess and return connection credentials."""
        try:
            raw = await request.json()
        except (json.JSONDecodeError, TypeError, ValueError):
            return self.json_error("Invalid JSON body", status=400)

        try:
            body = SessionHostCreateRequest.model_validate(raw)
        except ValidationError as validation_error:
            return self.json_error(f"Invalid request: {validation_error}", status=400)

        requested_version = body.version.strip() if body.version else None
        if requested_version == "":
            requested_version = None

        try:
            async with (
                self._registry.reserved_session_create(body.session_id) as slot,
                self._worktree_manager.session_workspace(
                    version=requested_version,
                    session_id=body.session_id,
                ) as workspace,
            ):
                if body.protocol == "webrtc":
                    assert body.sdp is not None
                    process, outcome = await spawn_standalone_webrtc_session(
                        session_id=body.session_id,
                        create_session_request=body.create_session_request,
                        offer_sdp=body.sdp,
                        working_directory=workspace.execution_root,
                        tracer=self._tracer,
                    )
                else:
                    process, outcome = await spawn_standalone_srt_session(
                        session_id=body.session_id,
                        create_session_request=body.create_session_request,
                        working_directory=workspace.execution_root,
                        tracer=self._tracer,
                    )

                if workspace.worktree_path is not None:
                    if isinstance(outcome, dict):
                        workspace.defer_worktree_removal_until_process_exits(process)
                    else:
                        if process.returncode is None:
                            process.terminate()
                        await process.wait()

                if isinstance(outcome, aiohttp.web.Response):
                    if process.returncode is None:
                        process.terminate()
                    return outcome

                slot.set_running_process(process)
                return aiohttp.web.json_response(_format_create_response(body, outcome))
        except WorkspacePreparationError:
            self._logger.exception(
                "Workspace preparation failed for session create",
            )
            return self.json_error(_OPAQUE_WORKSPACE_ERROR_MESSAGE, status=500)
        except SessionCreateSlotBusyError:
            return self.json_error("Session ID already active or being created on this host", status=409)


def _format_create_response(
    request_body: SessionHostCreateRequest,
    outcome: dict[str, Any],
) -> dict[str, Any]:
    """Return the JSON body for a successful `/create` response.

    For SRT, the subprocess writes the inner `CreateSessionResponse` dict; we wrap it under
    `create_session_response`. For WebRTC, the subprocess already writes the wrapped form
    (`{ create_session_response, sdp }`), so we pass it through.
    """
    if request_body.protocol == "webrtc":
        return outcome
    return {"create_session_response": outcome}
