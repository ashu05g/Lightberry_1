"""Helpers for generating checked-in SQLAlchemy model classes."""

import subprocess
from pathlib import Path
from typing import Final

from brains_server.db.paths import GENERATED_MODELS_PATH, PROJECT_ROOT

#: Default sqlacodegen generator for checked-in ORM models.
SQLACODEGEN_GENERATOR: Final = "declarative"

#: Tool requirement used when invoking sqlacodegen via uvx.
SQLACODEGEN_TOOL_SPEC: Final = "sqlacodegen>=4.0.0"

# Path to the project `scripts/fix` helper.
FIX_SCRIPT_PATH: Final = PROJECT_ROOT / "scripts" / "fix"


def generate_sqlalchemy_models(database_url: str, output_path: Path = GENERATED_MODELS_PATH) -> Path:
    """Generate SQLAlchemy model code from the live database schema.

    Args:
        database_url: Database URL for the target Postgres instance.
        output_path: Output file for generated model code.

    Returns:
        The output path that was written.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "uvx",
            "--from",
            SQLACODEGEN_TOOL_SPEC,
            "--with",
            "psycopg[binary]",
            "sqlacodegen",
            "--generator",
            SQLACODEGEN_GENERATOR,
            "--outfile",
            str(output_path),
            database_url.replace("+asyncpg", "+psycopg"),
        ],
        check=True,
    )
    # Run the repository's fix script on the generated file to apply formatting/linters.
    subprocess.run([str(FIX_SCRIPT_PATH), str(output_path)], check=True, cwd=PROJECT_ROOT)

    return output_path
