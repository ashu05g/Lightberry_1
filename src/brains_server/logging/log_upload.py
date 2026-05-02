"""Google Cloud Storage upload for session recordings."""

import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from google.cloud import storage

from brains_server.external_services.open_telemetry import get_tracer
from brains_server.logging.log_writer import LogWriter

_LOGGER = logging.getLogger(__name__)
_TRACER = get_tracer()

#: Environment variable for GCS bucket name.
GCS_SESSION_BUCKET_ENV_VAR: Final = "GCS_SESSION_BUCKET"


@_TRACER.start_as_current_span("Upload session recording")
def _upload_to_gcs(file_path: Path, bucket_name: str, session_id: str) -> None:
    """Upload a session log to GCS bucket.

    Args:
        file_path: The path to the log file.
        bucket_name: The name of the GCS bucket.
        session_id: The ID of the session.
    """
    client = storage.Client()
    now = datetime.now(tz=UTC)
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(f"sessions/{now.year}/{now.month:02d}/{now.day:02d}/{session_id}.mcap")
    blob.upload_from_filename(str(file_path))


def upload_session_log(log_writer: LogWriter, session_id: str) -> None:
    """Upload a session log to GCS.

    If `$GCS_SESSION_BUCKET` is not set, this function does nothing.

    NOTE: This function is synchronous because the GCS client library is blocking.

    Args:
        log_writer: The log writer.
        session_id: The ID of the session.
    """
    try:
        if bucket_name := os.getenv(GCS_SESSION_BUCKET_ENV_VAR):
            _upload_to_gcs(log_writer.file_path, bucket_name, session_id)
    except RuntimeError as e:
        _LOGGER.exception("Failed to upload session log to GCS", exc_info=e)
    finally:
        log_writer.file_path.unlink(missing_ok=True)
