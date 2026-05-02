import logging
from typing import Any

from brains_server.brains.shared_context import Slog


class SlogLoggerAdapter:
    """Logger that writes to both Python logging and the session HUD.

    Not a logging.Logger subclass — a wrapper that delegates to a real Logger and optionally forwards to slog via the
    `Slog` context provider.
    """

    def __init__(self, logger: logging.Logger, default_slog_channel: str | None = None) -> None:
        """Constructor.

        Args:
            logger: The underlying Logger to write to.
            default_slog_channel: The default Slog channel to write to.
        """
        self._logger = logger
        self._default_channel = default_slog_channel

    def _resolve_channel(self, override: str | bool | None) -> str | None:
        if override is False or override is None:
            return None
        if isinstance(override, str):
            return override
        return self._default_channel

    def _maybe_slog(self, channel_override: str | bool | None, msg: object, args: tuple[object, ...]) -> None:
        channel = self._resolve_channel(channel_override)
        if channel:
            formatted = str(msg) % args if args else str(msg)
            Slog.event(channel, formatted)

    def debug(self, msg: object, *args: object, slog_channel: str | bool | None = None, **kwargs: Any) -> None:  # noqa: ANN401
        self._logger.debug(msg, *args, **kwargs)
        if slog_channel is not None:
            self._maybe_slog(slog_channel, msg, args)

    def info(self, msg: object, *args: object, slog_channel: str | bool | None = True, **kwargs: Any) -> None:  #  noqa: ANN401
        self._logger.info(msg, *args, **kwargs)
        self._maybe_slog(slog_channel, msg, args)

    def warning(self, msg: object, *args: object, slog_channel: str | bool | None = True, **kwargs: Any) -> None:  # noqa: ANN401
        self._logger.warning(msg, *args, **kwargs)
        self._maybe_slog(slog_channel, msg, args)

    def error(self, msg: object, *args: object, slog_channel: str | bool | None = True, **kwargs: Any) -> None:  # noqa: ANN401
        self._logger.error(msg, *args, **kwargs)
        self._maybe_slog(slog_channel, msg, args)

    def exception(self, msg: object, *args: object, slog_channel: str | bool | None = True, **kwargs: Any) -> None:  # noqa: ANN401
        self._logger.exception(msg, *args, **kwargs)
        self._maybe_slog(slog_channel, msg, args)

    def __getattr__(self, name: str) -> object:
        """Delegate unknown attributes to the wrapped logger."""
        return getattr(self._logger, name)
