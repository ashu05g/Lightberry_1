"""SQL-first database migrations."""

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import sqlparse
from sqlalchemy import Column, MetaData, String, Table, bindparam, delete, insert, select
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine

from brains_server.db.paths import MIGRATION_TEMPLATES_ROOT, MIGRATIONS_ROOT, ensure_directory

#: Filename for the forward migration SQL file.
UPGRADE_FILENAME: Final = "upgrade.sql"

#: Filename for the rollback migration SQL file.
DOWNGRADE_FILENAME: Final = "downgrade.sql"

#: Table tracking applied SQL migrations.
MIGRATION_LEDGER_TABLE: Final = "schema_migrations"

_MIGRATION_LEDGER = Table(MIGRATION_LEDGER_TABLE, MetaData(), Column("name", String))


@dataclass(frozen=True)
class MigrationFiles:
    """Paths for a migration folder."""

    name: str
    path: Path
    upgrade_path: Path
    downgrade_path: Path


@dataclass(frozen=True)
class MigrationStatus:
    """Applied and pending migrations for a database."""

    applied: tuple[MigrationFiles, ...]
    pending: tuple[MigrationFiles, ...]


def slugify_migration_name(name: str) -> str:
    """Convert a migration name into a filesystem-safe slug.

    Args:
        name: The migration name provided by the user.

    Returns:
        A lowercase slug suitable for a folder name.

    Raises:
        ValueError: If the name cannot be converted into a non-empty slug.
    """
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if not slug:
        raise ValueError("Migration name must contain at least one alphanumeric character.")
    return slug


def discover_migrations(migrations_root: Path = MIGRATIONS_ROOT) -> list[MigrationFiles]:
    """Discover migration folders on disk.

    Args:
        migrations_root: Root directory containing migration folders.

    Returns:
        Sorted migration folders.

    Raises:
        FileNotFoundError: If a migration folder is missing `upgrade.sql` or `downgrade.sql`.
    """
    if not migrations_root.exists():
        return []

    migrations: list[MigrationFiles] = []
    for path in sorted(migrations_root.iterdir(), key=lambda item: item.name):
        if not path.is_dir() or path.name.startswith(".") or path.name.startswith("__"):
            continue

        upgrade_path = path / UPGRADE_FILENAME
        downgrade_path = path / DOWNGRADE_FILENAME
        if not upgrade_path.exists() or not downgrade_path.exists():
            raise FileNotFoundError(
                f"Migration {path.name} must include both {UPGRADE_FILENAME} and {DOWNGRADE_FILENAME}."
            )
        migrations.append(
            MigrationFiles(
                name=path.name,
                path=path,
                upgrade_path=upgrade_path,
                downgrade_path=downgrade_path,
            )
        )
    return migrations


def create_migration(
    name: str,
    migrations_root: Path = MIGRATIONS_ROOT,
    templates_root: Path = MIGRATION_TEMPLATES_ROOT,
) -> MigrationFiles:
    """Create a new migration folder from the SQL templates.

    Args:
        name: Human-readable migration name.
        migrations_root: Root directory containing migration folders.
        templates_root: Root directory containing migration templates.

    Returns:
        The created migration folder information.
    """
    slug = slugify_migration_name(name)
    generated_at = datetime.now(UTC)
    migration_name = f"{generated_at.strftime('%Y%m%d%H%M%S')}_{slug}"
    migration_path = ensure_directory(migrations_root) / migration_name
    if migration_path.exists():
        raise FileExistsError(f"Migration folder already exists: {migration_path}")

    context = {
        "{{ generated_at }}": generated_at.isoformat(),
        "{{ migration_id }}": migration_name,
        "{{ migration_name }}": name,
    }
    ensure_directory(migration_path)

    upgrade_path = migration_path / UPGRADE_FILENAME
    upgrade_path.write_text(_render_template(templates_root / "upgrade.sql.template", context), encoding="utf-8")

    downgrade_path = migration_path / DOWNGRADE_FILENAME
    downgrade_path.write_text(_render_template(templates_root / "downgrade.sql.template", context), encoding="utf-8")

    return MigrationFiles(
        name=migration_name,
        path=migration_path,
        upgrade_path=upgrade_path,
        downgrade_path=downgrade_path,
    )


async def apply_pending_migrations(database_url: str, migrations_root: Path = MIGRATIONS_ROOT) -> list[MigrationFiles]:
    """Apply all pending migrations.

    Args:
        database_url: Database URL for the target Postgres instance.
        migrations_root: Root directory containing migration folders.

    Returns:
        The migrations applied during this invocation.
    """
    engine = create_async_engine(database_url, future=True)
    try:
        async with engine.begin() as connection:
            await _ensure_migration_ledger(connection)
            applied_names = await _get_applied_migration_names(connection)
            discovered_migrations = discover_migrations(migrations_root)
            _validate_applied_migrations(applied_names, discovered_migrations)

        pending_migrations = [migration for migration in discovered_migrations if migration.name not in applied_names]
        applied_migrations: list[MigrationFiles] = []
        for migration in pending_migrations:
            async with engine.begin() as connection:
                await _execute_sql_file(connection, migration.upgrade_path)
                await connection.execute(
                    insert(_MIGRATION_LEDGER).values(name=bindparam("name")),
                    {"name": migration.name},
                )
            applied_migrations.append(migration)

        return applied_migrations
    finally:
        await engine.dispose()


async def rollback_migrations(
    database_url: str, steps: int = 1, migrations_root: Path = MIGRATIONS_ROOT
) -> list[MigrationFiles]:
    """Roll back the most recently applied migrations.

    Args:
        database_url: Database URL for the target Postgres instance.
        steps: Number of applied migrations to roll back.
        migrations_root: Root directory containing migration folders.

    Returns:
        The migrations rolled back during this invocation.
    """
    if steps < 1:
        raise ValueError("Rollback steps must be at least 1.")

    engine = create_async_engine(database_url, future=True)
    try:
        status = await get_migration_status(database_url, migrations_root=migrations_root, engine=engine)
        migrations_to_rollback = list(status.applied[-steps:])

        rolled_back_migrations: list[MigrationFiles] = []
        for migration in reversed(migrations_to_rollback):
            async with engine.begin() as connection:
                await _execute_sql_file(connection, migration.downgrade_path)
                await connection.execute(
                    delete(_MIGRATION_LEDGER).where(_MIGRATION_LEDGER.c.name == bindparam("name")),
                    {"name": migration.name},
                )
            rolled_back_migrations.append(migration)

        return rolled_back_migrations
    finally:
        await engine.dispose()


async def revert_migration_by_name(
    database_url: str,
    migration_name: str,
    migrations_root: Path = MIGRATIONS_ROOT,
) -> MigrationFiles:
    """Revert a specific applied migration by name.

    Args:
        database_url: Database URL for the target Postgres instance.
        migration_name: Migration folder name to revert.
        migrations_root: Root directory containing migration folders.

    Returns:
        The migration reverted during this invocation.

    Raises:
        ValueError: If the migration is unknown, unapplied, or not the latest applied migration.
    """
    normalized_migration_name = migration_name.strip()
    if not normalized_migration_name:
        raise ValueError("Migration name must not be blank.")

    status = await get_migration_status(database_url, migrations_root=migrations_root)
    known_migrations_by_name = {migration.name: migration for migration in [*status.applied, *status.pending]}
    if normalized_migration_name not in known_migrations_by_name:
        raise ValueError(f"Migration '{normalized_migration_name}' was not found under {migrations_root}.")

    if normalized_migration_name not in {migration.name for migration in status.applied}:
        raise ValueError(f"Migration '{normalized_migration_name}' has not been applied to this database.")

    latest_applied_migration = status.applied[-1]
    if latest_applied_migration.name != normalized_migration_name:
        raise ValueError(
            "Can only revert the most recently applied migration. "
            f"Latest applied migration is '{latest_applied_migration.name}'."
        )

    rolled_back_migrations = await rollback_migrations(database_url, steps=1, migrations_root=migrations_root)
    if not rolled_back_migrations:
        raise RuntimeError("No migrations were reverted.")
    return rolled_back_migrations[0]


async def get_migration_status(
    database_url: str,
    migrations_root: Path = MIGRATIONS_ROOT,
    engine: AsyncEngine | None = None,
) -> MigrationStatus:
    """Inspect applied and pending migrations.

    Args:
        database_url: Database URL for the target Postgres instance.
        migrations_root: Root directory containing migration folders.
        engine: Optional engine reuse for callers that already have one.

    Returns:
        The applied and pending migrations.
    """
    owns_engine = engine is None
    engine = engine or create_async_engine(database_url, future=True)

    try:
        async with engine.begin() as connection:
            await _ensure_migration_ledger(connection)
            applied_names = await _get_applied_migration_names(connection)

        discovered_migrations = discover_migrations(migrations_root)
        _validate_applied_migrations(applied_names, discovered_migrations)

        applied = tuple(migration for migration in discovered_migrations if migration.name in applied_names)
        pending = tuple(migration for migration in discovered_migrations if migration.name not in applied_names)
        return MigrationStatus(applied=applied, pending=pending)
    finally:
        if owns_engine:
            await engine.dispose()


async def _ensure_migration_ledger(connection: AsyncConnection) -> None:
    """Create the migration ledger table if it does not already exist.

    Args:
        connection: Active async SQLAlchemy connection.
    """
    await connection.exec_driver_sql(
        f"""
        CREATE TABLE IF NOT EXISTS {MIGRATION_LEDGER_TABLE} (
            name TEXT PRIMARY KEY,
            applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """
    )


async def _get_applied_migration_names(connection: AsyncConnection) -> set[str]:
    """Load the set of applied migration folder names.

    Args:
        connection: Active async SQLAlchemy connection.

    Returns:
        The names of applied migrations.
    """
    result = await connection.execute(select(_MIGRATION_LEDGER.c.name).order_by(_MIGRATION_LEDGER.c.name))
    return {row[0] for row in result}


def _validate_applied_migrations(applied_names: set[str], discovered_migrations: list[MigrationFiles]) -> None:
    """Ensure the database ledger matches the migration folders on disk.

    Args:
        applied_names: Names stored in the migration ledger.
        discovered_migrations: Migration folders discovered on disk.

    Raises:
        RuntimeError: If the database has applied migrations missing from the repo.
    """
    discovered_names = {migration.name for migration in discovered_migrations}
    missing_migrations = sorted(applied_names - discovered_names)
    if missing_migrations:
        raise RuntimeError(
            "Database has applied migrations that are not present in the repository: " + ", ".join(missing_migrations)
        )


async def _execute_sql_file(connection: AsyncConnection, sql_path: Path) -> None:
    """Execute every SQL statement in a migration file.

    Args:
        connection: Active async SQLAlchemy connection.
        sql_path: SQL file to execute.
    """
    sql_text = sql_path.read_text(encoding="utf-8")
    for statement in sqlparse.split(sql_text):
        if stripped_statement := statement.strip():
            await connection.exec_driver_sql(stripped_statement)


def _render_template(template_path: Path, context: dict[str, str]) -> str:
    """Render a migration template file.

    Args:
        template_path: Template file path.
        context: Placeholder replacements.

    Returns:
        The rendered template contents.
    """
    rendered_template = template_path.read_text(encoding="utf-8")
    for placeholder, replacement in context.items():
        rendered_template = rendered_template.replace(placeholder, replacement)
    return rendered_template
