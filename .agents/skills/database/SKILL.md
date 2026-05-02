---
name: database
description: Query the local Postgres database, create and apply SQL migrations, reset local DB state, and inspect the current schema for this repository. Use when the user asks about local database commands, migration workflows, schema checks, or psql access.
---

# Database Workflow

Use this skill for local database operations in this repository.

## Scope

- Target: local development database only (not production).
- Host: `localhost`
- Port: `55432`
- Database: `lightberry`
- User: `lightberry`
- Password: `lightberry`

## Query the local database

Direct connection with `psql`:

```bash
psql "postgresql://lightberry:lightberry@localhost:55432/lightberry"
```

One-off query:

```bash
psql "postgresql://lightberry:lightberry@localhost:55432/lightberry" -c "SELECT now();"
```

## Create a migration

```bash
uv run create-migration create_users_table
```

This creates a timestamped folder in `db/migrations/` with:

- `upgrade.sql`
- `downgrade.sql`

## Apply migrations to local database

```bash
uv run apply-migrations
```

Revert one migration when needed:

```bash
uv run db revert-migration <migration_id>
```

## Reset local database

Reset local Postgres state:

```bash
uv run db-reset
```

## Regenerate SQLAlchemy models

Regenerate SQLAlchemy models from local DB:

```bash
uv run db-models
```

Generated schema snapshot file:

- `src/brains_server/db/models_generated.py`

## Get the current database schema

In `psql`:

```sql
\dt
\d+ public.some_table
```

SQL view of schema objects:

```sql
SELECT table_schema, table_name
FROM information_schema.tables
WHERE table_type = 'BASE TABLE'
  AND table_schema NOT IN ('information_schema', 'pg_catalog')
ORDER BY table_schema, table_name;
```
