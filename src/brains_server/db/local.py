"""Helpers for the repo-local Postgres instance."""

import os
import shutil
import subprocess
from typing import Final

from brains_server.db.paths import (
    LOCAL_POSTGRES_DATA_ROOT,
    PROJECT_ROOT,
)

#: Docker Compose file for the repo-local services.
LOCAL_DOCKER_COMPOSE_PATH: Final = PROJECT_ROOT / "docker-compose.yaml"


#: Docker image used for privileged cleanup of bind-mounted local DB data.
LOCAL_DATA_CLEANUP_IMAGE: Final = "alpine:3.21"


def start_local_database() -> None:
    """Start the repo-local Postgres container."""
    _run_docker_compose(["up", "-d"])


def stop_local_database() -> None:
    """Stop the repo-local Postgres container."""
    _run_docker_compose(["down", "--remove-orphans", "postgres"])


def reset_local_database() -> None:
    """Delete local Postgres data and recreate the container."""
    _run_docker_compose(["down", "--remove-orphans", "--volumes", "postgres"])
    _wipe_local_postgres_data()
    _run_docker_compose(["up", "-d", "postgres"])


def tail_local_database_logs() -> None:
    """Tail local Postgres container logs."""
    _run_docker_compose(["compose", "logs", "-f", "postgres"])


def _run_docker_compose(arguments: list[str]) -> None:
    """Run a docker compose command for the local database.

    Args:
        arguments: Arguments to pass after `docker compose -f ...`.
    """
    LOCAL_POSTGRES_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment.setdefault("LOCAL_UID", str(os.getuid()))
    environment.setdefault("LOCAL_GID", str(os.getgid()))
    subprocess.run(
        ["docker", "compose", "-f", str(LOCAL_DOCKER_COMPOSE_PATH), *arguments],
        check=True,
        env=environment,
    )


def _wipe_local_postgres_data() -> None:
    """Wipe the local Postgres data directory, including permission-owned files."""
    try:
        shutil.rmtree(LOCAL_POSTGRES_DATA_ROOT)
    except FileNotFoundError:
        pass
    except OSError:
        # When postgres created files with restrictive permissions, remove them as root in a helper container.
        _wipe_local_postgres_data_with_docker()


def _wipe_local_postgres_data_with_docker() -> None:
    """Remove local Postgres data using a root container against the bind mount."""
    LOCAL_POSTGRES_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{LOCAL_POSTGRES_DATA_ROOT}:/target",
            LOCAL_DATA_CLEANUP_IMAGE,
            "sh",
            "-c",
            "rm -rf /target/* /target/.[!.]* /target/..?*",
        ],
        check=True,
    )
