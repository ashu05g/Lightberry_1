"""Primary Typer-based CLI for database workflows."""

import asyncio
import subprocess
import sys
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

import click
import typer
from google.auth.exceptions import DefaultCredentialsError
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm
from rich.table import Table
from sqlalchemy.exc import OperationalError

from brains_server.db.cli.errors import UserFacingError, print_user_facing_error
from brains_server.db.cli.models import generate_sqlalchemy_models
from brains_server.db.local import reset_local_database
from brains_server.db.migrations import (
    MigrationFiles,
    apply_pending_migrations,
    create_migration,
    revert_migration_by_name,
)
from brains_server.db.preflight import ensure_local_database_running
from brains_server.db.production import connect_to_production_database
from brains_server.db.urls import LOCAL_DATABASE_URL

_CONSOLE = Console()
_APP = typer.Typer(
    add_completion=False,
    no_args_is_help=False,
    rich_markup_mode="rich",
    help="Database workflows for brains-server.",
)


@_APP.callback(invoke_without_command=True)
def _root_command(context: typer.Context) -> None:
    """Render a short guide when run without subcommands."""
    if context.invoked_subcommand is not None:
        return
    _CONSOLE.print(_build_guide_panel())


@_APP.command("reset")
def reset_command() -> None:
    """Reset local Postgres state to an empty data directory."""
    reset_local_database()
    _CONSOLE.print("[green]Local Postgres reset complete.[/green]")


@_APP.command("create-migration")
def create_migration_command(
    name: str | None = typer.Argument(None, help="Migration name, e.g. create_users_table."),
) -> None:
    """Create a SQL migration folder."""
    if not name:
        raise UserFacingError(
            "Missing migration name.",
            hints=(
                "Run `uv run create-migration create_users_table`.",
                "Another example: `uv run create-migration add_robot_status_index`.",
            ),
        )
    migration = create_migration(name)
    _CONSOLE.print(f"[green]Created migration:[/green] {migration.path}")


@_APP.command("apply-migrations")
def apply_migrations_command(
    local: bool = typer.Option(False, "--local", help="Use repo-local Postgres."),
    prod: bool = typer.Option(False, "--prod", help="Use production over Tailscale."),
) -> None:
    asyncio.run(_apply_migrations_command(local=local, prod=prod))


async def _apply_migrations_command(
    local: bool,
    prod: bool,
) -> None:
    """Apply pending SQL migrations."""
    async with _resolve_target(local, prod) as database_url:
        applied_migrations = await apply_pending_migrations(database_url)
        _render_migration_apply_result(applied_migrations, database_url)
        _maybe_generate_models_after_migrations(applied_migrations, database_url)


@_APP.command("revert-migration")
def revert_migration_command(
    migration_name: str = typer.Argument(..., help="Migration folder name, e.g. 20260401120000_create_users_table."),
    local: bool = typer.Option(False, "--local", help="Use repo-local Postgres."),
    prod: bool = typer.Option(False, "--prod", help="Use production over Tailscale."),
) -> None:
    asyncio.run(_revert_migration_command(migration_name=migration_name, local=local, prod=prod))


async def _revert_migration_command(
    migration_name: str,
    local: bool,
    prod: bool,
) -> None:
    """Revert the most recently applied SQL migration by name."""
    async with _resolve_target(local, prod) as database_url:
        reverted_migration = await revert_migration_by_name(database_url, migration_name)
        _render_migration_revert_result(reverted_migration, database_url)
        _maybe_generate_models_after_migrations([reverted_migration], database_url)


@_APP.command("models")
def models_command() -> None:
    """Generate checked-in SQLAlchemy models from local Postgres."""
    ensure_local_database_running()
    output_path = generate_sqlalchemy_models(LOCAL_DATABASE_URL)
    _CONSOLE.print(f"[green]Generated models:[/green] {output_path}")


def run_db_cli(argv: Sequence[str]) -> None:
    """Run the Typer DB CLI with user-friendly error handling."""
    try:
        _APP(args=list(argv), prog_name="db", standalone_mode=False)
    except UserFacingError as error:
        print_user_facing_error(error)
        raise SystemExit(1) from error
    except click.ClickException as error:
        print_user_facing_error(UserFacingError(error.format_message()))
        raise SystemExit(error.exit_code) from error
    except FileNotFoundError as error:
        error_message = str(error)
        if "must include both upgrade.sql and downgrade.sql" in error_message:
            print_user_facing_error(
                UserFacingError(
                    error_message,
                    hints=(
                        "Ensure the migration folder contains both `upgrade.sql` and `downgrade.sql`.",
                        "If this folder was created by mistake, delete it from `db/migrations/`.",
                        "Or recreate it with `uv run create-migration <name>`.",
                    ),
                )
            )
            raise SystemExit(1) from error
        print_user_facing_error(
            UserFacingError(
                error_message,
                hints=("Check that required binaries are installed and available on PATH.",),
            )
        )
        raise SystemExit(1) from error
    except subprocess.CalledProcessError as error:
        command = error.cmd if isinstance(error.cmd, str) else " ".join(str(item) for item in error.cmd)
        print_user_facing_error(
            UserFacingError(
                f"Command failed (exit {error.returncode}): {command}",
                hints=("Re-run after fixing the command failure above.",),
            )
        )
        raise SystemExit(error.returncode) from error
    except OperationalError as error:
        if _looks_like_tailscale_connectivity_error(error):
            print_user_facing_error(
                UserFacingError(
                    "Could not connect to the production database over Tailscale.",
                    hints=(
                        "Ensure Tailscale is connected to the Lightberry tailnet.",
                        "Run `tailscale set --accept-routes` and retry.",
                    ),
                )
            )
        else:
            print_user_facing_error(UserFacingError(str(error)))
        raise SystemExit(1) from error
    except DefaultCredentialsError as error:
        print_user_facing_error(
            UserFacingError(
                "Could not read the production database password from GCP Secret Manager.",
                hints=(
                    "This usually means Application Default Credentials are missing.",
                    "Run `gcloud auth application-default login` and retry.",
                    "Or set `POSTGRES_PASSWORD` to bypass Secret Manager for this command.",
                ),
            )
        )
        raise SystemExit(1) from error
    except RuntimeError as error:
        print_user_facing_error(UserFacingError(str(error)))
        raise SystemExit(1) from error
    except ValueError as error:
        print_user_facing_error(UserFacingError(str(error)))
        raise SystemExit(1) from error


@asynccontextmanager
async def _resolve_target(local: bool, prod: bool) -> AsyncIterator[str]:
    """Yield a database URL for the selected target."""
    if local and prod:
        raise UserFacingError(
            "Select only one database target.",
            hints=(
                "Use no flag (or `--local`) for repo-local Postgres.",
                "Use `--prod` for the production database over Tailscale.",
            ),
        )
    if prod:
        async with connect_to_production_database() as database_url:
            yield database_url
            return
    if not local:
        _CONSOLE.print("[cyan]Defaulting to local database. Use `--prod` for production over Tailscale.[/cyan]")
    ensure_local_database_running()
    yield LOCAL_DATABASE_URL


def _build_guide_panel() -> Panel:
    """Build the top-level `uv run db` command guide panel."""
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Command", no_wrap=True)
    table.add_column("What it does")
    table.add_row("uv run db-reset", "Reset local Postgres data")
    table.add_row("uv run create-migration <name>", "Create SQL migration folder in db/migrations")
    table.add_row("uv run apply-migrations", "Apply pending local migrations (default)")
    table.add_row("uv run apply-migrations --prod", "Apply pending prod migrations")
    table.add_row("uv run db revert-migration <migration_id>", "Revert one applied local migration by id")
    table.add_row("uv run db revert-migration <migration_id> --prod", "Revert one applied prod migration by id")
    table.add_row("uv run db-models", "Generate models from local DB")
    return Panel(table, title="Database Commands", border_style="blue")


def _render_migration_apply_result(applied_migrations: Sequence[MigrationFiles], database_url: str) -> None:
    """Print migration apply results for a target database."""
    if applied_migrations:
        _CONSOLE.print(f"[green]Applied {len(applied_migrations)} migration(s)[/green] to {database_url}")
        for migration in applied_migrations:
            _CONSOLE.print(f"- {migration.name}")
        return
    _CONSOLE.print(f"[yellow]No pending migrations[/yellow] for {database_url}")


def _render_migration_revert_result(reverted_migration: MigrationFiles, database_url: str) -> None:
    """Print migration revert results for a target database."""
    _CONSOLE.print(f"[green]Reverted migration[/green] {reverted_migration.name} on {database_url}")


def _maybe_generate_models_after_migrations(applied_migrations: Sequence[MigrationFiles], database_url: str) -> None:
    """Prompt for ORM binding generation after migration changes."""
    if not applied_migrations:
        return
    if _should_generate_models_now():
        output_path = generate_sqlalchemy_models(database_url)
        _CONSOLE.print(f"[green]Generated models:[/green] {output_path}")
        return
    _CONSOLE.print("[yellow]Skipped ORM binding generation.[/yellow]")


def _should_generate_models_now() -> bool:
    """Return whether ORM bindings should be generated after migrations."""
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        _CONSOLE.print("[cyan]Non-interactive shell detected. Generating ORM bindings automatically.[/cyan]")
        return True
    return Confirm.ask("Generate ORM bindings now?", default=True, console=_CONSOLE)


def _looks_like_tailscale_connectivity_error(error: OperationalError) -> bool:
    message = str(error).lower()
    return "port 5432" in message and (
        "could not connect to server" in message
        or "connection refused" in message
        or "connection timed out" in message
        or "timeout expired" in message
        or "no route to host" in message
        or "network is unreachable" in message
    )
