"""Detect execution on Google Cloud compute."""

import json
import logging
import subprocess
import sys
from functools import lru_cache

_LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def is_gcp_environment() -> bool:
    """Return True when running on GCP (Google hardware from `hostnamectl`)."""
    if sys.platform != "linux":
        return False
    try:
        host_data = json.loads(subprocess.check_output(["hostnamectl", "--json=short"], text=True))
        hardware_model = host_data.get("HardwareModel", "")
        return "google" in hardware_model.lower()
    except subprocess.CalledProcessError:
        _LOGGER.warning("Failed to detect environment with hostnamectl")
        return False
