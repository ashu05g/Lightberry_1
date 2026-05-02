from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from brains_server.db.migrations import (
    MIGRATIONS_ROOT,
    MigrationFiles,
    MigrationStatus,
    create_migration,
    discover_migrations,
    revert_migration_by_name,
    slugify_migration_name,
)


def test_slugify_migration_name() -> None:
    """Slugify migration names into filesystem-safe identifiers."""
    assert slugify_migration_name("Create Users Table") == "create_users_table"


def test_slugify_migration_name_rejects_empty_names() -> None:
    """Reject migration names that do not contain alphanumeric characters."""
    with pytest.raises(ValueError, match="at least one alphanumeric character"):
        slugify_migration_name("!!!")


def test_create_migration_uses_sql_templates(tmp_path: Path) -> None:
    """Create a migration folder with upgrade and downgrade SQL files."""
    migrations_root = tmp_path / "migrations"
    templates_root = tmp_path / "templates"
    templates_root.mkdir()
    (templates_root / "upgrade.sql.template").write_text(
        "-- {{ migration_id }}\n-- {{ migration_name }}\n", encoding="utf-8"
    )
    (templates_root / "downgrade.sql.template").write_text("-- {{ generated_at }}\n", encoding="utf-8")

    migration = create_migration("Create Users Table", migrations_root=migrations_root, templates_root=templates_root)

    assert migration.path.parent == migrations_root
    assert migration.upgrade_path.read_text(encoding="utf-8").startswith("-- ")
    assert "Create Users Table" in migration.upgrade_path.read_text(encoding="utf-8")
    assert migration.downgrade_path.exists()


def test_discover_migrations_returns_sorted_directories(tmp_path: Path) -> None:
    """Return migration folders in lexical order."""
    second_migration_path = tmp_path / "20260101000002_second"
    first_migration_path = tmp_path / "20260101000001_first"
    for migration_path in [second_migration_path, first_migration_path]:
        migration_path.mkdir()
        (migration_path / "upgrade.sql").write_text("-- up\n", encoding="utf-8")
        (migration_path / "downgrade.sql").write_text("-- down\n", encoding="utf-8")

    discovered_migrations = discover_migrations(tmp_path)

    assert [migration.name for migration in discovered_migrations] == [
        "20260101000001_first",
        "20260101000002_second",
    ]


async def test_revert_migration_by_name_reverts_latest_applied_migration() -> None:
    """Revert one migration when the requested migration is the latest applied item."""
    first = _build_migration("20260101000001_first")
    second = _build_migration("20260101000002_second")
    status = MigrationStatus(applied=(first, second), pending=())

    with (
        patch("brains_server.db.migrations.get_migration_status", new=AsyncMock(return_value=status)),
        patch("brains_server.db.migrations.rollback_migrations", new=AsyncMock(return_value=[second])) as rollback_mock,
    ):
        reverted_migration = await revert_migration_by_name("postgresql://example", second.name)

    assert reverted_migration == second
    rollback_mock.assert_awaited_once_with("postgresql://example", steps=1, migrations_root=MIGRATIONS_ROOT)


async def test_revert_migration_by_name_rejects_unknown_migration() -> None:
    """Reject migration names that do not exist on disk."""
    first = _build_migration("20260101000001_first")
    status = MigrationStatus(applied=(first,), pending=())

    with (
        patch("brains_server.db.migrations.get_migration_status", new=AsyncMock(return_value=status)),
        pytest.raises(ValueError, match="was not found"),
    ):
        await revert_migration_by_name("postgresql://example", "20260101000009_missing")


async def test_revert_migration_by_name_requires_most_recent_applied_migration() -> None:
    """Reject rollbacks that skip newer applied migrations."""
    first = _build_migration("20260101000001_first")
    second = _build_migration("20260101000002_second")
    status = MigrationStatus(applied=(first, second), pending=())

    with (
        patch("brains_server.db.migrations.get_migration_status", new=AsyncMock(return_value=status)),
        pytest.raises(ValueError, match="most recently applied migration"),
    ):
        await revert_migration_by_name("postgresql://example", first.name)


def test_create_migration_renders_revert_command_template(tmp_path: Path) -> None:
    """Render migration id placeholders into downgrade command instructions."""
    migrations_root = tmp_path / "migrations"
    templates_root = tmp_path / "templates"
    templates_root.mkdir()
    (templates_root / "upgrade.sql.template").write_text("-- upgrade\n", encoding="utf-8")
    (templates_root / "downgrade.sql.template").write_text(
        "-- Revert with uv run db revert-migration {{ migration_id }}\n",
        encoding="utf-8",
    )

    migration = create_migration("Create Users Table", migrations_root=migrations_root, templates_root=templates_root)

    rendered_downgrade = migration.downgrade_path.read_text(encoding="utf-8")
    assert "uv run db revert-migration" in rendered_downgrade
    assert migration.name in rendered_downgrade


def _build_migration(name: str) -> MigrationFiles:
    """Build migration metadata for unit tests."""
    migration_path = Path(f"/tmp/{name}")
    return MigrationFiles(
        name=name,
        path=migration_path,
        upgrade_path=migration_path / "upgrade.sql",
        downgrade_path=migration_path / "downgrade.sql",
    )
