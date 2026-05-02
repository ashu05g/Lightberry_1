"""Debug logging utilities."""

import logging


def setup_debug_logging(verbose: bool) -> None:
    """Set up debug logging for the application.

    Args:
        verbose: If True enable some DEBUG-level logs, else INFO.
    """
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO)

    # Don't log HTTP access logs unless in verbose mode
    logging.getLogger("aiohttp.access").setLevel(logging.INFO if verbose else logging.WARNING)

    # Prevent some noisy third-party logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    for logger_name in [
        "aiobotocore.regions",
        "asyncio",
        "botocore.auth",
        "botocore.client",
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
    ]:
        logging.getLogger(logger_name).setLevel(logging.INFO)
