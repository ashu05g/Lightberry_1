"""Entrypoint wrappers for the Typer-based DB CLI."""

import sys
from collections.abc import Sequence

from brains_server.db.cli.app import run_db_cli


def db_main(argv: Sequence[str] | None = None) -> None:
    """Run the top-level DB command guide."""
    run_db_cli(_resolve_argv(argv))


def db_up_main(argv: Sequence[str] | None = None) -> None:
    """Start the repo-local Postgres database."""
    run_db_cli(["up", *_resolve_argv(argv)])


def db_down_main(argv: Sequence[str] | None = None) -> None:
    """Stop the repo-local Postgres database."""
    run_db_cli(["down", *_resolve_argv(argv)])


def db_reset_main(argv: Sequence[str] | None = None) -> None:
    """Delete and recreate the repo-local Postgres database."""
    run_db_cli(["reset", *_resolve_argv(argv)])


def db_studio_main(argv: Sequence[str] | None = None) -> None:
    """Open a lightweight database studio workflow."""
    run_db_cli(["studio", *_resolve_argv(argv)])


def create_migration_main(argv: Sequence[str] | None = None) -> None:
    """Create a new SQL migration folder."""
    run_db_cli(["create-migration", *_resolve_argv(argv)])


def apply_migrations_main(argv: Sequence[str] | None = None) -> None:
    """Apply pending migrations to the selected database."""
    run_db_cli(["apply-migrations", *_resolve_argv(argv)])


def db_models_main(argv: Sequence[str] | None = None) -> None:
    """Generate checked-in SQLAlchemy models for the selected database."""
    run_db_cli(["models", *_resolve_argv(argv)])


def _resolve_argv(argv: Sequence[str] | None) -> list[str]:
    """Resolve argv from either explicit values or the active process args."""
    if argv is not None:
        return list(argv)
    return sys.argv[1:]
