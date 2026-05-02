"""Preflight checks for DB CLI workflows."""

import socket

from brains_server.db.cli.errors import UserFacingError
from brains_server.db.paths import LOCAL_POSTGRES_HOST, LOCAL_POSTGRES_PORT


def ensure_local_database_running() -> None:
    """Ensure the repo-local Postgres endpoint is reachable."""
    if _is_tcp_port_open(LOCAL_POSTGRES_HOST, LOCAL_POSTGRES_PORT):
        return
    raise UserFacingError(
        "Local PostgreSQL is not reachable.",
        hints=(
            "Start it with `docker compose up`.",
            f"Expected host/port: {LOCAL_POSTGRES_HOST}:{LOCAL_POSTGRES_PORT}.",
        ),
    )


def _is_tcp_port_open(host: str, port: int, timeout_seconds: float = 0.25) -> bool:
    """Return whether a TCP host/port accepts connections."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_socket:
        probe_socket.settimeout(timeout_seconds)
        return probe_socket.connect_ex((host, port)) == 0
