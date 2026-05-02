"""Logging defaults for standalone HTTP services."""

import logging


def setup_service_logging(*, verbose: bool) -> None:
    """Configure root logging and common third-party log levels.

    Args:
        verbose: When True, use DEBUG on the root logger; otherwise INFO.
    """
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO)

    logging.getLogger("aiohttp.access").setLevel(logging.INFO if verbose else logging.WARNING)

    logging.getLogger("httpx").setLevel(logging.WARNING)
    for logger_name in (
        "aiobotocore.regions",
        "asyncio",
        "botocore.auth",
        "botocore.client",
        "botocore.configprovider",
        "botocore.endpoint",
        "botocore.hooks",
        "botocore.httpsession",
        "botocore.loaders",
        "botocore.parsers",
        "botocore.retryhandler",
        "botocore.session",
        "grpc._cython.cygrpc",
        "httpcore.connection",
        "httpcore.http11",
        "openai._base_client",
        "urllib3.connectionpool",
        "websockets.client",
    ):
        logging.getLogger(logger_name).setLevel(logging.INFO)
