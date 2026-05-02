"""Production database helpers backed by direct private-IP access over Tailscale."""

import asyncio
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Final
from urllib.parse import quote

from brains_server.platforms.gcp import GcpSecretAccessor, get_cloud_sql_private_ip

#: Environment variable for the production Postgres host.
POSTGRES_HOST_ENVIRONMENT_VARIABLE: Final = "POSTGRES_HOST"

#: Environment variable for the Cloud SQL database name.
POSTGRES_DATABASE_ENVIRONMENT_VARIABLE: Final = "POSTGRES_DATABASE"

#: Optional environment variable overriding the production Postgres port.
POSTGRES_PORT_ENVIRONMENT_VARIABLE: Final = "POSTGRES_PORT"

#: Default production Postgres port.
DEFAULT_PRODUCTION_PORT: Final = 5432

#: Default production GCP project (mirrors infrastructure/onboarding defaults).
DEFAULT_PRODUCTION_PROJECT_ID: Final = "lightberryserverprod"

#: Default production Postgres database name.
DEFAULT_PRODUCTION_DATABASE_NAME: Final = "lightberry"

#: Default production Cloud SQL instance name.
DEFAULT_PRODUCTION_INSTANCE_NAME: Final = "lightberry-postgres"

#: Default production Postgres application user.
DEFAULT_PRODUCTION_DATABASE_USERNAME: Final = "lightberry"

#: Default Secret Manager secret ID containing the production Postgres password.
DEFAULT_PRODUCTION_PASSWORD_SECRET_ID: Final = "lightberry-postgres-password"

#: Environment variable for the production Cloud SQL instance name.
POSTGRES_INSTANCE_NAME_ENVIRONMENT_VARIABLE: Final = "POSTGRES_INSTANCE_NAME"


@dataclass(frozen=True)
class ProductionDatabaseConfig:
    """Environment-backed production database connection settings."""

    project_id: str
    host: str
    port: int
    database_name: str
    user_name: str
    password_secret_id: str


def load_production_database_config() -> ProductionDatabaseConfig:
    """Load production database settings from optional environment overrides."""
    return _build_production_database_config(host=_resolve_production_host())


def _read_non_empty_environment_variable(name: str, default: str) -> str:
    """Return a stripped environment value, treating blanks and missing values as default."""
    return value.strip() if (value := os.getenv(name, "")) else default


@asynccontextmanager
async def connect_to_production_database() -> AsyncGenerator[str]:
    """Yield a direct production database URL over the private Cloud SQL IP.

    Yields:
        SQLAlchemy database URL for the production database.
    """
    production_database_config, password = await _load_production_database_connection()
    quoted_username = quote(production_database_config.user_name, safe="")
    quoted_password = quote(password, safe="")
    yield (
        f"postgresql+asyncpg://{quoted_username}:{quoted_password}"
        f"@{production_database_config.host}:{production_database_config.port}"
        f"/{production_database_config.database_name}"
    )


def _resolve_production_host() -> str:
    """Resolve the production host from env overrides or the Cloud SQL Admin API."""
    if (configured_host := os.getenv(POSTGRES_HOST_ENVIRONMENT_VARIABLE)) and (
        stripped_host := configured_host.strip()
    ):
        return stripped_host

    instance_name = _read_non_empty_environment_variable(
        POSTGRES_INSTANCE_NAME_ENVIRONMENT_VARIABLE,
        DEFAULT_PRODUCTION_INSTANCE_NAME,
    )
    project_id = _read_non_empty_environment_variable("POSTGRES_PROJECT_ID", DEFAULT_PRODUCTION_PROJECT_ID)
    return asyncio.run(get_cloud_sql_private_ip(project_id=project_id, instance_name=instance_name))


async def _load_production_database_connection() -> tuple[ProductionDatabaseConfig, str]:
    """Load production connection settings and password within a single event loop."""
    project_id = _read_non_empty_environment_variable("POSTGRES_PROJECT_ID", DEFAULT_PRODUCTION_PROJECT_ID)
    host = await _resolve_production_host_async(project_id)
    production_database_config = _build_production_database_config(host=host, project_id=project_id)
    password = await GcpSecretAccessor.get_secret(
        secret_name=production_database_config.password_secret_id,
        environment_variable="POSTGRES_PASSWORD",
    )
    return production_database_config, password


async def _resolve_production_host_async(project_id: str) -> str:
    """Resolve the production host from env overrides or the Cloud SQL Admin API."""
    if (configured_host := os.getenv(POSTGRES_HOST_ENVIRONMENT_VARIABLE)) and (
        stripped_host := configured_host.strip()
    ):
        return stripped_host

    instance_name = _read_non_empty_environment_variable(
        POSTGRES_INSTANCE_NAME_ENVIRONMENT_VARIABLE,
        DEFAULT_PRODUCTION_INSTANCE_NAME,
    )
    return await get_cloud_sql_private_ip(project_id=project_id, instance_name=instance_name)


def _build_production_database_config(
    host: str,
    project_id: str | None = None,
) -> ProductionDatabaseConfig:
    """Build production DB config from env values plus a resolved host."""
    return ProductionDatabaseConfig(
        project_id=project_id
        or _read_non_empty_environment_variable("POSTGRES_PROJECT_ID", DEFAULT_PRODUCTION_PROJECT_ID),
        host=host,
        port=int(
            _read_non_empty_environment_variable(
                POSTGRES_PORT_ENVIRONMENT_VARIABLE,
                str(DEFAULT_PRODUCTION_PORT),
            )
        ),
        database_name=_read_non_empty_environment_variable(
            POSTGRES_DATABASE_ENVIRONMENT_VARIABLE,
            DEFAULT_PRODUCTION_DATABASE_NAME,
        ),
        user_name=_read_non_empty_environment_variable(
            "POSTGRES_USER",
            DEFAULT_PRODUCTION_DATABASE_USERNAME,
        ),
        password_secret_id=_read_non_empty_environment_variable(
            "POSTGRES_PASSWORD_SECRET_ID",
            DEFAULT_PRODUCTION_PASSWORD_SECRET_ID,
        ),
    )
