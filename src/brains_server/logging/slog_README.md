# slog — Live Session Logger

`Slog` streams structured log events from the brains-server to a browser-based
viewer in real time. It is designed to be the simplest possible way to surface
debug information during a live session.

## Quick start — Task subclasses (preferred)

Any `Task` subclass that sets `slog_channel` gets automatic HUD forwarding via
`self.logger`. No explicit slog import needed:

```python
class MyTask(Task):
    slog_channel = "llm"  # all info/warning/error calls auto-forward to this channel

    async def run(self, ...):
        self.logger.info("Processing: %s", text)       # → Python log + HUD "llm" channel
        self.logger.debug("Verbose detail: %s", data)  # → Python log only (debug is opt-in)
        self.logger.debug("Also on HUD", slog_channel=True)  # → Python log + HUD "llm" channel
        self.logger.info("On a different channel", slog_channel="tool")  # → HUD "tool" channel
        self.logger.warning("Log only", slog_channel=False)  # → Python log only, suppress HUD
```

### SlogLogger behaviour

`SlogLogger` wraps the standard Python logger and optionally forwards to the
session HUD. The `slog_channel` kwarg controls forwarding per-call:

| Level     | Default `slog_channel` | Forwards to HUD?                     |
| --------- | ---------------------- | ------------------------------------ |
| `debug`   | `None`                 | No (opt-in with `slog_channel=True`) |
| `info`    | `True`                 | Yes (uses task's `slog_channel`)     |
| `warning` | `True`                 | Yes                                  |
| `error`   | `True`                 | Yes                                  |

Override per-call: `slog_channel=False` (suppress), `slog_channel="other"` (different channel), `slog_channel=True` (use default).

## Quick start — non-Task code

For code that is **not** a `Task` subclass (e.g. `DeepgramSpeechToText`), use
the `Slog` context provider directly:

```python
from brains_server.brains.shared_context import Slog as slog

slog.event("stt", "Final transcript: Hello world")
```

This is also needed for the `streaming()` context manager, which has no
`SlogLogger` equivalent:

```python
with slog.streaming("llm_stream") as update:
    for token in token_stream:
        update(accumulated_text + token)
# Stream is finalized automatically here, even if an exception occurred.
```

## API

### `slog.event(channel, message)`

Append a **permanent** log entry.

```python
slog.event("vad", "Decision: YES (134ms)")
slog.event("llm", "Tool call: set_volume(80)")
slog.event("tts", "First audio chunk sent (latency: 320ms)")
```

### `slog.stream(channel, message)`

Create or update a **streaming** entry that replaces itself in the viewer until
finalized. Use this for data that updates rapidly (interim transcripts, LLM
token accumulation).

```python
# Interim transcripts — each call replaces the previous
slog.stream("stt_interim", "Hello")
slog.stream("stt_interim", "Hello wor")
slog.stream("stt_interim", "Hello world!")

# Finalize — freezes the entry in place, next stream() creates a new one
slog.stream("stt_interim", None)
```

The `channel` string acts as the replacement key. While a channel is active,
new messages update the same line in the viewer. Passing `None` finalizes it.

### `slog.streaming(channel)` (preferred)

A context manager that yields an update callable and **automatically finalizes**
the stream on exit — including when an exception is raised. This is the preferred
API for scoped streaming because it guarantees finalization and avoids leaked
(never-finalized) streams.

```python
with slog.streaming("llm_stream") as update:
    for token in token_stream:
        update(accumulated_text + token)
# Stream is finalized automatically here, even if an exception occurred.
```

Use `slog.streaming()` whenever the stream has a clear start and end scope.
Reserve the lower-level `slog.stream()` for cases where the lifecycle spans
multiple call sites or callbacks (e.g. interim STT transcripts arriving via
event handlers).

## Channels

Channels are free-form strings. Use them to group related events visually. The
viewer color-codes entries by channel. Suggested conventions:

| Channel       | Use for                                          |
| ------------- | ------------------------------------------------ |
| `stt`         | Final transcripts                                |
| `stt_interim` | Interim/partial transcripts (stream mode)        |
| `vad`         | Voice activity detection decisions               |
| `llm`         | LLM responses, tool calls                        |
| `llm_stream`  | LLM response tokens as they arrive (stream mode) |
| `tts`         | Text-to-speech events                            |
| `tool`        | Motor cortex / tool invocations and results      |
| `session`     | Session lifecycle events                         |

You can use any string — these are just conventions.

## How it works

1. `Slog` is a `ContextProvider[SessionLogger | None]` — it resolves the
   `SessionLogger` for the current task system thread directly from the
   runner's context dict (no global registry lookup needed).
2. `SlogLogger` wraps a standard Python `logging.Logger` and optionally
   forwards `info`/`warning`/`error` calls to the session HUD via `Slog`.
   Each `Task` subclass gets a `SlogLogger` automatically — set `slog_channel`
   on the class to enable forwarding.
3. The `SessionLogger` instance is owned by the `Session` object and passed
   into the `SystemRunner` context at build time via `create_thinking_agent`.
4. Log entries are appended to a ring buffer (2000 entries) and broadcast to
   connected WebSocket clients via `asyncio.run_coroutine_threadsafe()`.
5. If no clients are connected, the call returns immediately (no serialization).

## Viewing logs

When a session starts, the server logs a URL:

```
Live logs at http://<host>:<port>/sessions/<session_id>/logs
```

Open that URL in a browser. The page connects via WebSocket, replays buffered
history, and then streams live updates.

## Where it runs

- **SlogLogger / Slog calls** execute synchronously on the `SystemRunner`
  thread (same thread as your task code). They are non-blocking — the actual
  WebSocket send is dispatched to the aiohttp event loop.
- **WebSocket handling** runs on the main aiohttp event loop.
- **The viewer** is a static HTML/JS page served from `brains_server/ui/`.

## Files

| File                                 | Purpose                              |
| ------------------------------------ | ------------------------------------ |
| `logging/session_logger.py`          | `SessionLogger` + `SlogLogger`       |
| `brains/shared_context.py`           | `Slog` context provider              |
| `ui/logs.html`                       | Viewer page                          |
| `ui/logs.js`                         | WebSocket client and rendering logic |
| `server/log_routes.py`               | Route registration and handlers      |
| `server/srt_orchestration_server.py` | Session lifecycle hooks              |
| `server/server_base.py`              | Lingering session management         |
