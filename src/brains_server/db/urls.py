"""Database URL helpers."""

import os
from typing import Final
from urllib.parse import SplitResult, urlsplit, urlunsplit

from brains_server.db.paths import (
    LOCAL_POSTGRES_DATABASE,
    LOCAL_POSTGRES_HOST,
    LOCAL_POSTGRES_PASSWORD,
    LOCAL_POSTGRES_PORT,
    LOCAL_POSTGRES_USER,
)
from brains_server.db.production import connect_to_production_database
from lightberry_service_utilities.gcp_environment import is_gcp_environment

#: SQLAlchemy URL for the repo-local Postgres instance.
LOCAL_DATABASE_URL: Final = (
    f"postgresql+asyncpg://{LOCAL_POSTGRES_USER}:{LOCAL_POSTGRES_PASSWORD}"
    f"@{LOCAL_POSTGRES_HOST}:{LOCAL_POSTGRES_PORT}/{LOCAL_POSTGRES_DATABASE}"
)


def normalize_postgres_url(database_url: str) -> str:
    """Normalize a Postgres SQLAlchemy URL to the asyncpg driver."""
    parsed = urlsplit(database_url)
    if not parsed.scheme:
        raise ValueError("Database URL is missing a scheme.")
    if not parsed.scheme.startswith("postgres"):
        raise ValueError("Only PostgreSQL database URLs are supported.")

    return urlunsplit(
        SplitResult(
            scheme="postgresql+asyncpg",
            netloc=parsed.netloc,
            path=parsed.path,
            query=parsed.query,
            fragment=parsed.fragment,
        )
    )


async def get_runtime_database_url() -> str:
    """Return the runtime database URL for the current environment."""
    if postgres_url := os.getenv("POSTGRES_URL"):
        return postgres_url
    if is_gcp_environment():
        async with connect_to_production_database() as production_database_url:
            return normalize_postgres_url(production_database_url)

    return LOCAL_DATABASE_URL


def to_libpq_database_url(database_url: str) -> str:
    """Convert a SQLAlchemy Postgres URL into a libpq-compatible URL."""
    return database_url.replace("postgresql+asyncpg://", "postgresql://", 1)
