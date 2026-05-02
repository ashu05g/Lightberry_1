"""Tests for GCP session host discovery helpers."""

from google.cloud.compute_v1.types import AccessConfig, Instance, InstanceGroupManager, NetworkInterface

from orchestration_service.gcp_session_host_discovery import (
    _instance_reference_from_self_link,
    _managed_instance_group_references_from_group_managers,
    _ManagedInstanceGroupReference,
    _resource_name_from_self_link,
    _session_host_record_from_instance,
)


def test_managed_instance_group_references_from_group_managers_filters_by_prefix() -> None:
    group_managers = [
        InstanceGroupManager(
            name="session-host-a",
            zone="https://www.googleapis.com/compute/v1/projects/test-project/zones/us-central1-a",
        ),
        InstanceGroupManager(
            name="other-service-a",
            zone="https://www.googleapis.com/compute/v1/projects/test-project/zones/us-central1-b",
        ),
    ]

    assert _managed_instance_group_references_from_group_managers(
        group_managers,
        location_collection="zones",
        location_attribute="zone",
        instance_group_prefix="session-host-",
    ) == (
        _ManagedInstanceGroupReference(
            location_collection="zones",
            location_name="us-central1-a",
            manager_name="session-host-a",
        ),
    )


def test_managed_instance_group_references_from_group_managers_reads_regions() -> None:
    group_managers = [
        InstanceGroupManager(
            name="session-host-regional",
            region="https://www.googleapis.com/compute/v1/projects/test-project/regions/us-central1",
        ),
    ]

    assert _managed_instance_group_references_from_group_managers(
        group_managers,
        location_collection="regions",
        location_attribute="region",
        instance_group_prefix="session-host-",
    ) == (
        _ManagedInstanceGroupReference(
            location_collection="regions",
            location_name="us-central1",
            manager_name="session-host-regional",
        ),
    )


def test_managed_instance_group_references_from_group_managers_falls_back_to_region_when_zone_missing() -> None:
    group_managers = [
        InstanceGroupManager(
            name="session-host-staging-us-west1-mig",
            region="https://www.googleapis.com/compute/v1/projects/test-project/regions/us-west1",
        ),
    ]

    assert _managed_instance_group_references_from_group_managers(
        group_managers,
        location_collection="zones",
        location_attribute="zone",
        instance_group_prefix="session-host-",
    ) == (
        _ManagedInstanceGroupReference(
            location_collection="regions",
            location_name="us-west1",
            manager_name="session-host-staging-us-west1-mig",
        ),
    )


def test_instance_reference_from_self_link_reads_zone_and_name() -> None:
    assert _instance_reference_from_self_link(
        "https://www.googleapis.com/compute/v1/projects/test-project/zones/us-central1-b/instances/session-host-123",
    ) == ("us-central1-b", "session-host-123")


def test_resource_name_from_self_link_reads_final_segment() -> None:
    assert (
        _resource_name_from_self_link(
            "https://www.googleapis.com/compute/v1/projects/test-project/regions/us-central1",
        )
        == "us-central1"
    )


def test_session_host_record_from_instance_sets_external_ip_addresses() -> None:
    instance = Instance(
        status="RUNNING",
        zone="https://www.googleapis.com/compute/v1/projects/test-project/zones/us-central1-a",
        network_interfaces=[
            NetworkInterface(
                network_i_p="10.0.0.12",
                access_configs=[AccessConfig(nat_i_p="35.1.2.3")],
                ipv6_access_configs=[AccessConfig(external_ipv6="2600:1900::abcd")],
            ),
        ],
    )

    record = _session_host_record_from_instance(
        instance,
        8081,
        101,
        instance_group_name="session-host-main",
        instance_group_location="us-central1",
        gcp_project_id="test-project",
    )

    assert record is not None
    assert record.base_url == "http://10.0.0.12:8081"
    assert record.external_ip_v4 == "35.1.2.3"
    assert record.external_ip_v6 == "2600:1900::abcd"
