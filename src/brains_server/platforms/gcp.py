"""GCP platform utilities."""

import asyncio
import logging
import os
from typing import ClassVar, Final

import aiohttp
import google.auth
import google.auth.transport.requests
from google.api_core.exceptions import NotFound
from google.cloud.secretmanager_v1 import SecretManagerServiceAsyncClient

from brains_server.platforms.common import SecretAccesor

_LOGGER = logging.getLogger(__name__)

#: Base URL for GCP metadata service.
_GCP_METADATA_BASE_URL: Final = "http://metadata.google.internal/computeMetadata/v1"

#: Required header for GCP metadata requests.
_GCP_METADATA_HEADERS: Final = {"Metadata-Flavor": "Google"}

#: Timeout for metadata requests in seconds.
_METADATA_TIMEOUT_SECONDS: Final = 5

#: URL for GCP zone metadata.
_GCP_ZONE_URL: Final = f"{_GCP_METADATA_BASE_URL}/instance/zone"

#: Cloud SQL Admin API root URL.
_CLOUD_SQL_ADMIN_BASE_URL: Final = "https://sqladmin.googleapis.com/v1"

#: European region prefixes for GDPR compliance.
_EUROPEAN_REGION_PREFIXES: Final = frozenset(["europe-", "eu-"])


async def get_gcp_region() -> str | None:
    """Query GCP metadata service for the current region.

    Returns:
        The region name (e.g., "us-central1", "europe-west1") or None if not on GCP.
    """
    timeout = aiohttp.ClientTimeout(total=_METADATA_TIMEOUT_SECONDS)

    try:
        async with (
            aiohttp.ClientSession(timeout=timeout) as session,
            session.get(_GCP_ZONE_URL, headers=_GCP_METADATA_HEADERS) as response,
        ):
            if response.status != 200:
                _LOGGER.warning("Failed to get GCP zone: HTTP %s", response.status)
                return None

            # Zone format: "projects/PROJECT_ID/zones/REGION-ZONE"
            # e.g., "projects/123456789/zones/us-central1-a"
            zone_path = await response.text()
            zone_name = zone_path.strip().split("/")[-1]  # "us-central1-a"
            # Region is zone without the trailing letter suffix
            return "-".join(zone_name.rsplit("-", 1)[:-1])  # "us-central1"
    except (aiohttp.ClientError, TimeoutError) as error:
        _LOGGER.warning("Failed to query GCP metadata for region: %s", error)
        return None


def is_european_region(region: str | None) -> bool:
    """Check if the given region is in Europe (for GDPR compliance).

    Args:
        region: The GCP region name, or None.

    Returns:
        True if the region is European, False otherwise or if region is None.
    """
    if region is None:
        return False
    region_lower = region.lower()
    return any(region_lower.startswith(prefix) for prefix in _EUROPEAN_REGION_PREFIXES)


async def get_gcp_external_ipv4s() -> list[str]:
    """Query GCP metadata service for external IPv4 addresses.

    Returns:
        List of external IPv4 addresses from all network interfaces.
    """
    external_ips: list[str] = []
    timeout = aiohttp.ClientTimeout(total=_METADATA_TIMEOUT_SECONDS)

    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            # Get list of network interfaces
            interfaces_url = f"{_GCP_METADATA_BASE_URL}/instance/network-interfaces/"
            async with session.get(interfaces_url, headers=_GCP_METADATA_HEADERS) as response:
                if response.status != 200:
                    _LOGGER.warning("Failed to get network interfaces: HTTP %s", response.status)
                    return external_ips

                interfaces_text = await response.text()
                interface_indices = [line.rstrip("/") for line in interfaces_text.strip().split("\n") if line]

            # Get external IP for each interface
            for index in interface_indices:
                external_ip_url = (
                    f"{_GCP_METADATA_BASE_URL}/instance/network-interfaces/{index}/access-configs/0/external-ip"
                )
                async with session.get(external_ip_url, headers=_GCP_METADATA_HEADERS) as response:
                    if response.status == 200 and (ip := (await response.text()).strip()):
                        external_ips.append(ip)
                    elif response.status != 404:
                        _LOGGER.debug("No external IP for interface %s: HTTP %s", index, response.status)

    except aiohttp.ClientError:
        _LOGGER.exception("Failed to query GCP metadata service")
        raise
    except TimeoutError:
        _LOGGER.exception("Timeout querying GCP metadata service")
        raise

    return external_ips


async def get_cloud_sql_private_ip(project_id: str, instance_name: str) -> str:
    """Query the Cloud SQL Admin API for an instance's private IP address."""
    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    credentials.refresh(google.auth.transport.requests.Request())
    timeout = aiohttp.ClientTimeout(total=_METADATA_TIMEOUT_SECONDS)
    instance_url = f"{_CLOUD_SQL_ADMIN_BASE_URL}/projects/{project_id}/instances/{instance_name}"

    async with (
        aiohttp.ClientSession(timeout=timeout) as session,
        session.get(
            instance_url,
            headers={"Authorization": f"Bearer {credentials.token}"},
        ) as response,
    ):
        response.raise_for_status()
        payload = await response.json()

    for address in payload.get("ipAddresses", []):
        if address.get("type") == "PRIVATE" and (private_ip := address.get("ipAddress")):
            return private_ip

    raise ValueError(f"Cloud SQL instance {project_id}/{instance_name} does not expose a private IP.")


class GcpSecretAccessor(SecretAccesor):
    """Accessor for secrets stored in GCP Secret Manager."""

    singleton: ClassVar[GcpSecretAccessor | None] = None

    def __init__(self, project_id: str = "lightberryserverprod") -> None:
        """Constructor.

        Args:
            project_id: GCP project ID where secrets are stored.
        """
        self._loop = asyncio.get_running_loop()
        self._client = SecretManagerServiceAsyncClient()
        self._project_id = project_id

    def is_compatible_with_loop(self, event_loop: asyncio.AbstractEventLoop) -> bool:
        """Check whether this accessor can be reused on the given event loop."""
        return self._loop is event_loop and not self._loop.is_closed()

    @classmethod
    async def get_secret(
        cls,
        secret_name: str,
        environment_variable: str,
        version: str = "latest",
    ) -> str:
        """Retrieve a secret value from GCP Secret Manager.

        Args:
            secret_name: Name of the secret to retrieve.
            environment_variable: Environment variable name to use to override the secret value.
            version: Version of the secret to retrieve.

        Returns:
            The secret value as a string.
        """
        if env_value := os.getenv(environment_variable):
            return env_value
        active_loop = asyncio.get_running_loop()
        if cls.singleton is None or not cls.singleton.is_compatible_with_loop(active_loop):
            cls.singleton = GcpSecretAccessor()
        secret = await cls.singleton.get_secret_value(secret_name, version)
        if secret is None:
            _LOGGER.error("Secret %s version %s not found in GCP Secret Manager", secret_name, version)
            raise ValueError(f"Secret {secret_name} version {version} not found in GCP Secret Manager")
        return secret

    async def get_secret_value(self, secret_name: str, version: str) -> str | None:
        """Retrieve a secret value from GCP Secret Manager.

        Args:
            secret_name: Name of the secret to retrieve.
            version: Version of the secret to retrieve.

        Returns:
            The secret value as a string if it exists, None otherwise.
        """
        try:
            response = await self._client.access_secret_version(
                request={"name": f"projects/{self._project_id}/secrets/{secret_name}/versions/{version}"}
            )
        except NotFound:
            return None
        return response.payload.data.decode("utf-8")
