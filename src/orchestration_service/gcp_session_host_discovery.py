"""Discover session host VMs in the same GCP project via managed instance groups."""

import asyncio
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final
from urllib.parse import urlparse

import aiohttp
from google.cloud.compute_v1 import (
    InstanceGroupManagersClient,
    InstancesClient,
    RegionInstanceGroupManagersClient,
    RegionsClient,
)
from google.cloud.compute_v1.types import (
    AggregatedListInstanceGroupManagersRequest,
    Instance,
    InstanceGroupManager,
    NetworkInterface,
)

from orchestration_service.session_host_registry import SessionHostRecord

_LOGGER = logging.getLogger(__name__)

#: Default prefix used to locate session host managed instance groups.
DEFAULT_SESSION_HOST_INSTANCE_GROUP_PREFIX: Final = "session-host-"

#: Zonal resource collection name in Compute Engine self links.
_ZONES_COLLECTION: Final = "zones"

#: Regional resource collection name in Compute Engine self links.
_REGIONS_COLLECTION: Final = "regions"

#: Metadata server URL for the active GCP project id.
_GCP_METADATA_PROJECT_ID_URL: Final = "http://metadata.google.internal/computeMetadata/v1/project/project-id"

#: Metadata request timeout (seconds).
_METADATA_TIMEOUT_SECONDS: Final = 15.0

#: Required header for GCP metadata requests.
_GCP_METADATA_HEADERS: Final = {"Metadata-Flavor": "Google"}


@dataclass(frozen=True, slots=True)
class _ManagedInstanceGroupReference:
    """One zonal or regional managed instance group reference."""

    location_collection: str
    location_name: str
    manager_name: str


async def gcp_project_id_from_metadata_server() -> str:
    """Read the project id from the GCE metadata server.

    Raises:
        RuntimeError: Metadata could not be read (not on GCE or network failure).
    """
    try:
        async with (
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=_METADATA_TIMEOUT_SECONDS)) as session,
            session.get(
                _GCP_METADATA_PROJECT_ID_URL,
                headers=_GCP_METADATA_HEADERS,
            ) as response,
        ):
            if response.status != 200:
                raise RuntimeError(
                    f"Could not read GCP project id from metadata server (HTTP {response.status})",
                )
            return (await response.text()).strip()
    except aiohttp.ClientError as error:
        raise RuntimeError("Could not read GCP project id from metadata server") from error


def _discover_session_hosts_with_compute_client(
    project_id: str,
    *,
    instance_group_prefix: str,
    http_port: int,
) -> list[SessionHostRecord]:
    """Blocking Compute Engine API walk; run via `asyncio.to_thread` from async code."""
    instance_client = InstancesClient()
    zonal_group_manager_client = InstanceGroupManagersClient()
    regional_group_manager_client = RegionInstanceGroupManagersClient()
    group_references = _discover_managed_instance_group_references(
        project_id,
        instance_group_prefix=instance_group_prefix,
        zonal_group_manager_client=zonal_group_manager_client,
        regional_group_manager_client=regional_group_manager_client,
        regions_client=RegionsClient(),
    )

    records_by_url: dict[str, SessionHostRecord] = {}
    for group_reference in group_references:
        for record in _discover_session_hosts_for_group(
            project_id,
            group_reference=group_reference,
            http_port=http_port,
            instance_client=instance_client,
            zonal_group_manager_client=zonal_group_manager_client,
            regional_group_manager_client=regional_group_manager_client,
        ):
            records_by_url.setdefault(record.base_url, record)

    return [records_by_url[base_url] for base_url in sorted(records_by_url)]


async def discover_session_hosts_via_instance_groups(
    *,
    instance_group_prefix: str = DEFAULT_SESSION_HOST_INSTANCE_GROUP_PREFIX,
    http_port: int = 80,
) -> list[SessionHostRecord]:
    """Discover session hosts by expanding managed instance groups with a name prefix.

    Managed instance groups whose names start with `instance_group_prefix` are discovered across zonal and regional
    scopes. All RUNNING members of those groups are expanded into session host records.

    Args:
        instance_group_prefix: Managed instance group name prefix used for discovery.
        http_port: TCP port for the session host HTTP API.

    Returns:
        Records sorted by base URL for stable ordering.
    """
    project_id = await gcp_project_id_from_metadata_server()
    return await asyncio.to_thread(
        _discover_session_hosts_with_compute_client,
        project_id,
        instance_group_prefix=instance_group_prefix,
        http_port=http_port,
    )


def _discover_managed_instance_group_references(
    project_id: str,
    *,
    instance_group_prefix: str,
    zonal_group_manager_client: InstanceGroupManagersClient,
    regional_group_manager_client: RegionInstanceGroupManagersClient,
    regions_client: RegionsClient,
) -> tuple[_ManagedInstanceGroupReference, ...]:
    group_references: dict[_ManagedInstanceGroupReference, None] = {}

    zonal_list_request = AggregatedListInstanceGroupManagersRequest(project=project_id)
    for _scope_key, scoped in zonal_group_manager_client.aggregated_list(request=zonal_list_request):
        for group_reference in _managed_instance_group_references_from_group_managers(
            scoped.instance_group_managers,
            location_collection=_ZONES_COLLECTION,
            location_attribute="zone",
            instance_group_prefix=instance_group_prefix,
        ):
            group_references.setdefault(group_reference, None)

    for region in regions_client.list(project=project_id):
        if not region.name:
            continue
        for group_reference in _managed_instance_group_references_from_group_managers(
            tuple(regional_group_manager_client.list(project=project_id, region=str(region.name))),
            location_collection=_REGIONS_COLLECTION,
            location_attribute="region",
            instance_group_prefix=instance_group_prefix,
        ):
            group_references.setdefault(group_reference, None)

    return tuple(group_references)


def _discover_session_hosts_for_group(
    project_id: str,
    *,
    group_reference: _ManagedInstanceGroupReference,
    http_port: int,
    instance_client: InstancesClient,
    zonal_group_manager_client: InstanceGroupManagersClient,
    regional_group_manager_client: RegionInstanceGroupManagersClient,
) -> list[SessionHostRecord]:
    if group_reference.location_collection == _ZONES_COLLECTION:
        group_manager = zonal_group_manager_client.get(
            project=project_id,
            zone=group_reference.location_name,
            instance_group_manager=group_reference.manager_name,
        )
        managed_instances = zonal_group_manager_client.list_managed_instances(
            project=project_id,
            zone=group_reference.location_name,
            instance_group_manager=group_reference.manager_name,
        )
    else:
        group_manager = regional_group_manager_client.get(
            project=project_id,
            region=group_reference.location_name,
            instance_group_manager=group_reference.manager_name,
        )
        managed_instances = regional_group_manager_client.list_managed_instances(
            project=project_id,
            region=group_reference.location_name,
            instance_group_manager=group_reference.manager_name,
        )

    instance_group_manager_id = int(group_manager.id) if group_manager.id is not None else None
    records: list[SessionHostRecord] = []
    for managed_instance in managed_instances:
        if managed_instance.instance_status.upper() != "RUNNING" or not managed_instance.instance:
            continue
        if (instance_reference := _instance_reference_from_self_link(str(managed_instance.instance))) is None:
            _LOGGER.warning("Skipping managed instance with unexpected URL: %s", managed_instance.instance)
            continue
        zone_name, instance_name = instance_reference
        instance = instance_client.get(project=project_id, zone=zone_name, instance=instance_name)
        if record := _session_host_record_from_instance(
            instance,
            http_port,
            instance_group_manager_id,
            instance_group_name=group_reference.manager_name,
            instance_group_location=group_reference.location_name,
            gcp_project_id=project_id,
        ):
            records.append(record)
    return records


def _managed_instance_group_references_from_group_managers(
    group_managers: Iterable[InstanceGroupManager] | None,
    *,
    location_collection: str,
    location_attribute: str,
    instance_group_prefix: str,
) -> tuple[_ManagedInstanceGroupReference, ...]:
    references: list[_ManagedInstanceGroupReference] = []
    for group_manager in group_managers or ():
        if not group_manager.name.startswith(instance_group_prefix):
            continue
        location_url = group_manager.zone if location_attribute == "zone" else group_manager.region
        resolved_location_collection = location_collection
        if not location_url and location_attribute == "zone":
            location_url = group_manager.region
            resolved_location_collection = _REGIONS_COLLECTION
        elif not location_url and location_attribute == "region":
            location_url = group_manager.zone
            resolved_location_collection = _ZONES_COLLECTION
        if not location_url:
            _LOGGER.warning(
                "Skipping managed instance group %s: missing %s and fallback location URLs",
                group_manager.name,
                location_attribute,
            )
            continue
        if (location_name := _resource_name_from_self_link(location_url)) is None:
            _LOGGER.warning(
                "Skipping managed instance group %s: unexpected %s URL %s",
                group_manager.name,
                location_attribute,
                location_url,
            )
            continue
        references.append(
            _ManagedInstanceGroupReference(
                location_collection=resolved_location_collection,
                location_name=location_name,
                manager_name=group_manager.name,
            ),
        )
    return tuple(references)


def _instance_reference_from_self_link(instance_self_link: str) -> tuple[str, str] | None:
    segments = _resource_path_segments(instance_self_link)
    if _ZONES_COLLECTION not in segments or "instances" not in segments:
        return None
    zone_index = segments.index(_ZONES_COLLECTION)
    instance_index = segments.index("instances")
    return (
        None
        if zone_index + 1 >= len(segments) or instance_index + 1 >= len(segments)
        else (segments[zone_index + 1], segments[instance_index + 1])
    )


def _resource_path_segments(resource_url: str) -> list[str]:
    return [segment for segment in urlparse(resource_url).path.split("/") if segment]


def _resource_name_from_self_link(resource_url: str) -> str | None:
    return segments[-1] if (segments := _resource_path_segments(resource_url)) else None


def _session_host_record_from_instance(
    instance: Instance,
    http_port: int,
    instance_group_manager_id: int | None,
    *,
    instance_group_name: str | None,
    instance_group_location: str | None,
    gcp_project_id: str | None,
) -> SessionHostRecord | None:
    if str(instance.status).upper() != "RUNNING":
        return None
    zone_name = str(instance.zone).rstrip("/").split("/")[-1]
    interfaces = instance.network_interfaces
    if not interfaces:
        _LOGGER.error("Skipping instance %s: no network interfaces", instance.name)
        return None
    internal_ip = _primary_internal_ipv4(interfaces)
    if internal_ip is None:
        _LOGGER.error("Skipping instance %s: no internal IPv4 on the first NIC", instance.name)
        return None
    return SessionHostRecord(
        base_url=f"http://{internal_ip}:{http_port}",
        availability_zone=zone_name,
        instance_group_manager_id=instance_group_manager_id,
        instance_group_name=instance_group_name,
        instance_group_location=instance_group_location,
        gcp_project_id=gcp_project_id,
        external_ip_v4=_primary_external_ipv4(interfaces),
        external_ip_v6=_primary_external_ipv6(interfaces),
    )


def _primary_internal_ipv4(interfaces: Sequence[NetworkInterface]) -> str | None:
    return str(ip) if (ip := interfaces[0].network_i_p) else None


def _primary_external_ipv4(interfaces: Sequence[NetworkInterface]) -> str | None:
    for access_config in interfaces[0].access_configs:
        if access_config and (nat_ip := access_config.nat_i_p):
            return str(nat_ip)
    return None


def _primary_external_ipv6(interfaces: Sequence[NetworkInterface]) -> str | None:
    for ipv6_access_config in interfaces[0].ipv6_access_configs:
        if ipv6_access_config and (external_ipv6 := ipv6_access_config.external_ipv6):
            return str(external_ipv6)
    return None
