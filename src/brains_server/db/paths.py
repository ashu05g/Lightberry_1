"""Filesystem paths and local database constants."""

from pathlib import Path
from typing import Final

#: Project root directory.
PROJECT_ROOT: Final = Path(__file__).resolve().parents[3]

#: Directory containing database migrations and templates.
DB_ROOT: Final = PROJECT_ROOT / "db"

#: Root directory for SQL migration folders.
MIGRATIONS_ROOT: Final = DB_ROOT / "migrations"

#: Root directory for SQL migration templates.
MIGRATION_TEMPLATES_ROOT: Final = DB_ROOT / "templates"

#: Root directory for repo-local state.
LOCAL_ROOT: Final = PROJECT_ROOT / "local"

#: Repo-local Postgres data directory.
LOCAL_POSTGRES_DATA_ROOT: Final = LOCAL_ROOT / "postgres"

#: Repo-local Postgres host.
LOCAL_POSTGRES_HOST: Final = "127.0.0.1"

#: Repo-local Postgres port.
LOCAL_POSTGRES_PORT: Final = 55432

#: Repo-local Postgres database name.
LOCAL_POSTGRES_DATABASE: Final = "lightberry"

#: Repo-local Postgres username.
LOCAL_POSTGRES_USER: Final = "lightberry"

#: Repo-local Postgres password.
LOCAL_POSTGRES_PASSWORD: Final = "lightberry"

#: Generated SQLAlchemy models output path.
GENERATED_MODELS_PATH: Final = PROJECT_ROOT / "src" / "brains_server" / "db" / "models_generated.py"


def ensure_directory(path: Path) -> Path:
    """Create a directory if it does not already exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path
