# Brains Server

The Lightberrry brains server.

## Architecture

- The session manager spawns sessions for robots.
- Each session maps 1:1 to a robot.
- Each session contains a task system that runs the backend for the robot.
  - The task system may be reconfigured and restarted at runtime.

```mermaid
flowchart BT
    Robot[Robot]

    subgraph Orchestrator["Cloud Orchestrator"]
        direction TB
        Manager[Session Manager]

        Manager .->|Create / Destroy| Session1
        Manager .->|Create / Destroy| SessionN

        subgraph Session1["Session 1"]
            direction TB
            TaskSystem1["Task System"]
        end
        subgraph SessionN["Session N"]
            direction TB
            TaskSystemN["Task System"]
        end

    end

    %% Session setup
    Robot -->|Request Session| Manager
    Manager -->|Return Session Endpoint| Robot

    %% Runtime data flow
    Robot AudioEdge@<-->|Audio Stream| Session1
    Robot DataEdge@<-->|Data Stream| Session1
    Robot VideoEdge@-->|Video Stream| Session1

    AudioEdge@{ animation: fast }
    DataEdge@{ animation: fast }
    VideoEdge@{ animation: slow }
```

To explore the task graph the sessions run use a graphviz viewer like `xdot src/brains_server/agents/thinking_agent.dot`.

## Set up

- Install [UV](https://docs.astral.sh/uv/)
- Install [prek](https://github.com/j178/prek) and run `prek install`
- Install PortAudio (`brew install portaudio` or `sudo apt install -y libportaudio2`)

### Google Artifact Repository

If you get a 401 Unauthorized error when installing dependencies:

- Check that `keyring --list-backends | grep -i google` returns the `GooglePythonAuth` backend. If `keyring` is not install or is not using the Google backend, run `uv tool install keyring --with keyrings.google-artifactregistry-auth`
- Check that you are logged in: `gcloud auth application-default login`

## Run the SRT server

**Note**: Before starting the SRT server make sure you've got Grafana and Postgres running with `docker compose up -d`.

```bash
uv run --group=srt brains-server-srt
```

## Database

The project uses Postgres with a SQL-first migration system. Run `uv run db` at any time for a quick command reference.

### Local workflow

```bash
docker compose up         # Start the local Postgres container
uv run apply-migrations   # Apply pending migrations
uv run db revert-migration <migration_id>  # Revert one applied migration
uv run db-studio          # Open psql to the local database
```

Local data is stored in `local/postgres/`. To start fresh:

```bash
uv run db-reset           # Wipe data and recreate the container
docker compose down       # Stop the container
```

### Production

Pass `--prod` to connect to the production database:

```bash
uv run db-studio --prod          # Open psql to production
uv run apply-migrations --prod   # Apply pending migrations to production
uv run db revert-migration <migration_id> --prod  # Revert one applied migration in prod
```

### Migrations

Create a new migration:

```bash
uv run create-migration create_users_table
```

This creates a timestamped folder under `db/migrations/` with `upgrade.sql` and `downgrade.sql`.
Each generated `downgrade.sql` includes the exact `uv run db revert-migration <migration_id>` command for that migration.
After applying or reverting migrations, the CLI prompts whether to regenerate ORM bindings. You can also regenerate them manually:

```bash
uv run db-models
```

## Run with local audio and video

```bash
uv run --group=local brains-server-local --api-key API_KEY_FOR_DEVICE
```

## Running tests

```bash
uv run pytest --doctest-modules src/
```

## Running Resimulation

See [src/brains_server/task_system/README.md](./src/brains_server/task_system/README.md) for details on resimulation.

```bash
uv run brains-server-resimulation --api-key API_KEY_FOR_DEVICE --input-file test.wav --output-file output.wav
```

## Generating documentation

### Markdown

To generate documentation in Markdown format:

```bash
uv run pdoc --output-dir=docs brains_server lightberry
```

### HTML

To generate documentation in HTML format:

```bash
uv run pdoc --output-dir=docs --html brains_server lightberry
```
