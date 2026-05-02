"""Download and cache files from Google Cloud Storage keyed by blob ETag."""

import asyncio
import logging
import re
import tempfile
from pathlib import Path
from typing import Final
from urllib.parse import urlparse

from google.cloud import storage
from opentelemetry import trace

_LOGGER = logging.getLogger(__name__)

_GCS_URI_SCHEME: Final = "gs"
_ETAG_SANITIZE_PATTERN: Final = re.compile(r"[^A-Za-z0-9._-]")


def _download_sync(gcs_uri: str, cache_dir: Path) -> Path:
    """Synchronously download `gcs_uri` into `cache_dir`, returning the cached path."""
    parsed_url = urlparse(gcs_uri)
    if parsed_url.scheme != _GCS_URI_SCHEME or not parsed_url.netloc or not parsed_url.path.lstrip("/"):
        raise ValueError(f"Expected a 'gs://bucket/key' URI, got {gcs_uri!r}")

    key = parsed_url.path.lstrip("/")
    client = storage.Client()
    bucket = client.bucket(parsed_url.netloc)
    blob = bucket.get_blob(key)
    if blob is None:
        raise FileNotFoundError(f"GCS object not found: {gcs_uri}")
    if not blob.etag:
        raise RuntimeError(f"GCS object has no ETag: {gcs_uri}")

    sanitized_etag: str = _ETAG_SANITIZE_PATTERN.sub("_", blob.etag.strip().strip('"'))
    cache_path = cache_dir / f"{sanitized_etag}{Path(key).suffix}"
    if cache_path.exists():
        _LOGGER.info("Using cached GCS object %s at %s", gcs_uri, cache_path)
        return cache_path

    cache_dir.mkdir(parents=True, exist_ok=True)
    partial_path = cache_path.with_suffix(cache_path.suffix + ".part")
    _LOGGER.debug("Downloading %s to %s", gcs_uri, cache_path)
    blob.download_to_filename(str(partial_path))
    partial_path.replace(cache_path)
    return cache_path


async def download_gcs_file_to_cache(
    gcs_uri: str,
    tracer: trace.Tracer,
    cache_dir: Path | None = None,
) -> Path:
    """Download a GCS object to a local cache directory keyed by its ETag.

    If a file with the matching ETag already exists under `cache_dir`, the download is skipped.

    Args:
        gcs_uri: The `gs://bucket/key` URI to download.
        tracer: OpenTelemetry tracer used to span the download.
        cache_dir: Directory to cache downloaded files. Defaults to the system temp dir.

    Returns:
        The path to the cached local file.

    Raises:
        ValueError: If `gcs_uri` is not a `gs://` URI.
        FileNotFoundError: If the GCS object does not exist.
        RuntimeError: If the GCS object does not expose an ETag.
    """
    resolved_cache_dir = cache_dir if cache_dir is not None else Path(tempfile.gettempdir())
    with tracer.start_as_current_span("Download GCS file to cache") as span:
        span.set_attribute("gcs.uri", gcs_uri)
        span.set_attribute("cache.dir", str(resolved_cache_dir))
        return await asyncio.to_thread(_download_sync, gcs_uri, resolved_cache_dir)
