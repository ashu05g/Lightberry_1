"""Spawn and monitor standalone-session subprocesses (SRT and WebRTC)."""

import asyncio
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Final

import aiohttp.web
import opentelemetry.trace.status
from opentelemetry import trace
from opentelemetry.propagate import inject

_LOGGER = logging.getLogger(__name__)

#: INTERNAL span around `uv run brains-server-*-standalone` and waiting for credentials JSON.
_SPAWN_SESSION_SUBPROCESS_SPAN_NAME: Final = "session_host.spawn_session_subprocess"

#: W3C trace context carrier (JSON) for linking the standalone process to the session host span.
_SESSION_CREATION_TRACE_ENV: Final = "SESSION_CREATION_TRACE"

#: Max seconds to wait for the standalone process to write its response file.
_SESSION_RESPONSE_WAIT_SECONDS: Final = 60.0

#: Max bytes of subprocess log to include in error logs.
_SUBPROCESS_LOG_PREVIEW_BYTES: Final = 4000


def _safe_log_filename_fragment(session_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "_", session_id)
    return cleaned[:120] if len(cleaned) > 120 else cleaned


async def wait_for_session_response_file(
    response_path: Path,
    process: asyncio.subprocess.Process,
    subprocess_log_path: Path,
    *,
    wait_seconds: float = _SESSION_RESPONSE_WAIT_SECONDS,
) -> dict[str, Any] | aiohttp.web.Response | None:
    """Poll until `response_path` contains JSON or the process exits or timeout.

    Returns:
        Parsed response dict, an aiohttp error response, or `None` on timeout.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait_seconds
    response_payload: dict[str, Any] | None = None

    while loop.time() < deadline:
        if response_path.is_file() and response_path.stat().st_size > 0:
            raw_text = response_path.read_text(encoding="utf-8")
            if raw_text.strip():
                try:
                    parsed = json.loads(raw_text)
                except json.JSONDecodeError:
                    await asyncio.sleep(0.05)
                    continue
                if isinstance(parsed, dict):
                    response_payload = parsed
                    break
                return aiohttp.web.json_response(
                    {"error": "Session response must be a JSON object"},
                    status=500,
                )

        if process.returncode is not None:
            if process.returncode != 0:
                log_preview = await asyncio.to_thread(_read_log_tail_text, subprocess_log_path)
                _LOGGER.error(
                    "standalone session exited with code %s subprocess_log=%s tail=%s",
                    process.returncode,
                    subprocess_log_path,
                    log_preview,
                )
                return aiohttp.web.json_response(
                    {"error": "Session subprocess failed before writing a response"},
                    status=500,
                )
            _LOGGER.error("standalone session exited before a response was available")
            return aiohttp.web.json_response(
                {"error": "Session subprocess ended before writing a response"},
                status=500,
            )

        await asyncio.sleep(0.05)

    if response_payload is None:
        _LOGGER.error("Timed out waiting for session response file")
        process.terminate()
        return None

    return response_payload


def _read_log_tail_text(log_path: Path) -> str:
    if not log_path.is_file():
        return ""
    try:
        data = log_path.read_bytes()
        if len(data) > _SUBPROCESS_LOG_PREVIEW_BYTES:
            data = data[-_SUBPROCESS_LOG_PREVIEW_BYTES:]
        return data.decode(errors="replace")
    except OSError:
        return ""


async def _wait_and_log_on_error(
    process: asyncio.subprocess.Process,
    subprocess_log_path: Path,
    session_id: str,
) -> None:
    """Wait for the subprocess to exit and log on error."""
    try:
        returncode = await process.wait()
        if returncode == 0:
            return
        log_preview = await asyncio.to_thread(_read_log_tail_text, subprocess_log_path)
        _LOGGER.error(
            "Session subprocess exited with code %s session_id=%s subprocess_log=%s tail=%s",
            returncode,
            session_id,
            subprocess_log_path,
            log_preview,
        )
    except Exception:
        _LOGGER.exception("Failed while watching subprocess exit for session_id=%s", session_id)


async def _spawn_standalone_session(
    *,
    session_id: str,
    request_payload: dict[str, Any],
    uv_group: str,
    script_name: str,
    log_filename_prefix: str,
    working_directory: Path | None,
    tracer: trace.Tracer,
) -> tuple[asyncio.subprocess.Process, dict[str, Any] | aiohttp.web.Response]:
    """Shared subprocess spawn + response-file wait used by both SRT and WebRTC paths."""
    request_path: str | None = None
    response_path: Path | None = None

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        delete=False,
        suffix=".json",
    ) as request_file:
        json.dump(request_payload, request_file)
        request_path = request_file.name

    with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as response_tmp:
        response_path = Path(response_tmp.name)

    assert request_path is not None
    assert response_path is not None

    cwd_arg = os.fspath(working_directory) if working_directory is not None else None

    try:
        with (
            tracer.start_as_current_span(
                _SPAWN_SESSION_SUBPROCESS_SPAN_NAME,
                kind=trace.SpanKind.INTERNAL,
            ) as subprocess_span,
            tempfile.NamedTemporaryFile(
                prefix=log_filename_prefix,
                suffix=f"-{_safe_log_filename_fragment(session_id)}.log",
                delete=False,
                mode="wb",
            ) as log_handle,
        ):
            subprocess_span.set_attribute("session.id", session_id)
            subprocess_span.set_attribute("session.protocol", uv_group)
            subprocess_log_path = Path(log_handle.name)
            _LOGGER.info("Created new %s session: %s", uv_group, subprocess_log_path)

            exec_kwargs: dict[str, Any] = {
                "stdout": log_handle,
                "stderr": asyncio.subprocess.STDOUT,
            }
            if cwd_arg is not None:
                exec_kwargs["cwd"] = cwd_arg

            trace_carrier: dict[str, str] = {}
            inject(trace_carrier)
            env = dict(SESSION_CREATION_TRACE_CARRIER=json.dumps(trace_carrier), **os.environ)
            env.pop("VIRTUAL_ENV", None)
            env["OTEL_SERVICE_NAME"] = "brains-server"

            try:
                process = await asyncio.create_subprocess_exec(
                    "uv",
                    "run",
                    f"--group={uv_group}",
                    script_name,
                    "--request-file",
                    request_path,
                    "--response-file",
                    os.fspath(response_path),
                    "--session-id",
                    session_id,
                    **exec_kwargs,
                    env=env,
                )

                outcome = await wait_for_session_response_file(
                    response_path,
                    process,
                    subprocess_log_path,
                )
            except Exception as exc:
                subprocess_span.record_exception(exc)
                subprocess_span.set_status(
                    opentelemetry.trace.status.Status(opentelemetry.trace.status.StatusCode.ERROR),
                )
                raise

            if outcome is None:
                subprocess_span.set_status(
                    opentelemetry.trace.status.Status(
                        opentelemetry.trace.status.StatusCode.ERROR,
                        "Timed out waiting for session response file",
                    ),
                )
                return process, aiohttp.web.json_response(
                    {"error": "Timed out waiting for session response"},
                    status=504,
                )
            if not isinstance(outcome, dict):
                subprocess_span.set_status(
                    opentelemetry.trace.status.Status(
                        opentelemetry.trace.status.StatusCode.ERROR,
                        "Session subprocess returned an error response",
                    ),
                )
            else:
                subprocess_span.set_status(
                    opentelemetry.trace.status.Status(opentelemetry.trace.status.StatusCode.OK),
                )
                asyncio.create_task(_wait_and_log_on_error(process, subprocess_log_path, session_id))
            return process, outcome
    finally:
        Path(request_path).unlink(missing_ok=True)
        response_path.unlink(missing_ok=True)


async def spawn_standalone_srt_session(
    *,
    session_id: str,
    create_session_request: dict[str, Any],
    working_directory: Path | None = None,
    tracer: trace.Tracer,
) -> tuple[asyncio.subprocess.Process, dict[str, Any] | aiohttp.web.Response]:
    """Start a standalone SRT session subprocess and wait for credentials JSON.

    The response payload (when not an error) is the inner `CreateSessionResponse` dict
    written by the subprocess.
    """
    return await _spawn_standalone_session(
        session_id=session_id,
        request_payload=create_session_request,
        uv_group="srt",
        script_name="brains-server-srt-standalone",
        log_filename_prefix="session-host-srt-",
        working_directory=working_directory,
        tracer=tracer,
    )


async def spawn_standalone_webrtc_session(
    *,
    session_id: str,
    create_session_request: dict[str, Any],
    offer_sdp: str,
    working_directory: Path | None = None,
    tracer: trace.Tracer,
) -> tuple[asyncio.subprocess.Process, dict[str, Any] | aiohttp.web.Response]:
    """Start a standalone WebRTC session subprocess and wait for the SDP answer.

    The request file written for the subprocess wraps both the create-session request
    and the SDP offer. The response payload (when not an error) is a dict shaped like
    `{ "create_session_response": ..., "sdp": ... }`.
    """
    return await _spawn_standalone_session(
        session_id=session_id,
        request_payload={
            "create_session_request": create_session_request,
            "offer_sdp": offer_sdp,
        },
        uv_group="srt",
        script_name="brains-server-webrtc-standalone",
        log_filename_prefix="session-host-webrtc-",
        working_directory=working_directory,
        tracer=tracer,
    )
