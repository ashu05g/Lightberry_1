import asyncio
import contextlib
import datetime
import enum
import logging
from typing import TYPE_CHECKING

import aiohttp
import aiohttp.web
from google.protobuf import json_format
from opentelemetry import trace

from brains_server.brains.pipeline_configuration import PipelineConfiguration, PipelineError, get_pipeline
from brains_server.db.runtime import DatabaseRuntime
from brains_server.external_services.airtable import AirtableClient
from brains_server.server.session import Session
from lightberry.v1 import cloud_interface_pb2

if TYPE_CHECKING:
    from brains_server.logging.session_logger import SessionLogger

_LOGGER = logging.getLogger(__name__)


class ConnectionState(enum.Enum):
    """Connection states for devices.

    Make sure to update Airtable "Status" field options if this is changed.
    """

    CONNECTED = "Connected"
    NOT_CONNECTED = "Not Connected"


class ServerBase[T: Session]:
    """Base class for brains servers."""

    def __init__(self, host: str, http_port: int, loop: asyncio.AbstractEventLoop) -> None:
        """Constructor.

        Args:
            host: Host address to bind to.
            http_port: Port number to listen on.
            loop: The asyncio event loop to use.
        """
        self.host = host
        self.http_port = http_port
        self.loop = loop

        self.airtable_client = loop.run_until_complete(AirtableClient.from_environment())
        self.database_runtime = loop.run_until_complete(DatabaseRuntime.from_runtime_environment())
        self.sessions: dict[str, T] = {}
        self._lingering_sessions: dict[str, T] = {}

        self.app = aiohttp.web.Application(loop=self.loop)
        self.app.router.add_get("/health", lambda _request: aiohttp.web.Response(text="OK"))
        self.app.on_shutdown(self._handle_stop)

    def start(self) -> None:
        """Start the HTTP server."""
        _LOGGER.info(
            "Starting HTTP server at http://%s%s", self.host, f":{self.http_port}" if self.http_port != 80 else ""
        )
        aiohttp.web.run_app(
            self.app,
            # Listen on all interfaces if host is empty or set to wildcard
            host=self.host if self.host not in frozenset({"", "0.0.0.0", "::"}) else None,
            port=self.http_port,
            loop=self.loop,
        )

    def stop(self) -> None:
        """Stop the HTTP server."""
        for session in self.sessions.values():
            session.stop()

    def end_session(self, session_id: str) -> None:
        """End a session, moving it to lingering state for log access."""
        session = self.sessions.pop(session_id, None)
        if session is None:
            return
        if session.session_logger is not None:
            session.session_logger.mark_ended()
            self._lingering_sessions[session_id] = session
            self._schedule_session_cleanup(session_id)

    def _schedule_session_cleanup(self, session_id: str) -> None:
        """Schedule deferred cleanup of a lingering session.

        The session lingers for 5 minutes so the log viewer remains accessible after disconnect. If the user has
        saved the logs, cleanup is skipped.
        """

        async def _cleanup() -> None:
            await asyncio.sleep(5 * 60)
            lingering = self._lingering_sessions.get(session_id)
            if lingering is None:
                return
            if lingering.session_logger and lingering.session_logger.saved:
                return
            if lingering.session_logger:
                lingering.session_logger.close_all_clients()
            self._lingering_sessions.pop(session_id, None)

        with contextlib.suppress(RuntimeError):
            asyncio.run_coroutine_threadsafe(_cleanup(), self.loop)

    def get_all_session_loggers(self) -> dict[str, SessionLogger]:
        """Return all session loggers from active and lingering sessions."""
        result: dict[str, SessionLogger] = {}
        for sid, session in self.sessions.items():
            if session.session_logger is not None:
                result[sid] = session.session_logger
        for sid, session in self._lingering_sessions.items():
            if session.session_logger is not None:
                result[sid] = session.session_logger
        return result

    def get_lingering_session(self, session_id: str) -> T | None:
        """Return a lingering session by ID."""
        return self._lingering_sessions.get(session_id)

    async def _update_device_info(self, create_session_request: cloud_interface_pb2.CreateSessionRequest) -> None:
        """Update device info in Airtable.

        Args:
            create_session_request: The incoming session request.
        """
        last_connected_date = datetime.datetime.now(tz=datetime.UTC).isoformat()
        await self.airtable_client.update(
            "Devices",
            create_session_request.api_key,
            {
                "Serial Number": create_session_request.robot_info.serial_number
                if create_session_request.robot_info
                else "Unknown",
                "Model": create_session_request.robot_info.robot_model
                if create_session_request.robot_info
                else "Unknown",
                "Manufacturer": create_session_request.robot_info.robot_manufacturer
                if create_session_request.robot_info
                else "Unknown",
                "Device Tools": json_format.MessageToJson(
                    create_session_request.available_tools, preserving_proto_field_name=True
                ),
                "Last Connected Date": last_connected_date,
            },
        )

    async def set_connection_state(
        self,
        device_api_key: str,
        connection_state: ConnectionState,
        session_logs_url: str | None = None,
    ) -> None:
        """Update connection state info in Airtable.

        Args:
            device_api_key: The API key of the device.

            connection_state: The new connection state to persist.
            session_logs_url: Optional session logs URL to store on the device record.
        """
        if connection_state is ConnectionState.CONNECTED:
            last_connected_date = datetime.datetime.now(tz=datetime.UTC).isoformat()
            fields: dict[str, str] = {
                "Status": connection_state.value,
                "Last Connected Date": last_connected_date,
            }
            if session_logs_url is not None:
                fields["Session Logs URL"] = session_logs_url
            await self.airtable_client.update("Devices", device_api_key, fields)
        else:
            await self.airtable_client.update(
                "Devices",
                device_api_key,
                {
                    "Status": connection_state.value,
                    "Session Logs URL": "",
                },
            )

    async def create_pipeline(
        self,
        create_session_request: cloud_interface_pb2.CreateSessionRequest,
        update_device_info: bool = False,
        cors_headers: dict[str, str] | None = None,
    ) -> PipelineConfiguration | aiohttp.web.Response:
        """Create a pipeline configuration.

        Args:
            create_session_request: The incoming session request.
            update_device_info: Whether to update device info in Airtable.
            cors_headers: Optional CORS headers to include in error responses.

        Returns:
            Either a `PipelineConfiguration` or an error response.
        """
        current_span = trace.get_current_span()
        current_span.set_attribute("robot_info.serial_number", create_session_request.robot_info.serial_number)
        current_span.set_attribute(
            "robot_info.robot_manufacturer", create_session_request.robot_info.robot_manufacturer
        )
        current_span.set_attribute("robot_info.robot_model", create_session_request.robot_info.robot_model)
        try:
            pipeline = await get_pipeline(self.airtable_client, create_session_request)
        except PipelineError as e:
            return aiohttp.web.json_response({"error": str(e)}, status=403, headers=cors_headers or {})
        if update_device_info:
            self.loop.create_task(self._update_device_info(create_session_request))

        if pipeline is None:
            return aiohttp.web.json_response({"error": "Device not found"}, status=404, headers=cors_headers or {})

        pipeline.tool_descriptions = list(create_session_request.available_tools.tools)
        return pipeline

    async def _handle_stop(self, app: aiohttp.web.Application) -> None:  # noqa: ARG002
        self.stop()
        await self.database_runtime.aclose()
