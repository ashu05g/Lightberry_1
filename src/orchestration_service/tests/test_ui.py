"""Tests for orchestration status page rendering."""

from orchestration_service.session_host_registry import SessionHostRecord
from orchestration_service.ui import render_status_page


def test_status_page_groups_hosts_by_instance_group_and_links_group() -> None:
    rows = [
        (
            SessionHostRecord(
                base_url="http://10.0.0.1:80",
                availability_zone="us-central1-a",
                instance_group_name="session-host-main",
                instance_group_location="us-central1",
                gcp_project_id="test-project",
            ),
            None,
            "Failed to reach session host: timeout",
        ),
        (
            SessionHostRecord(
                base_url="http://10.0.0.2:80",
                availability_zone="us-central1-b",
                instance_group_name="session-host-main",
                instance_group_location="us-central1",
                gcp_project_id="test-project",
            ),
            None,
            "Failed to reach session host: timeout",
        ),
    ]

    page = render_status_page(rows)

    assert page.count("Instance group:") == 1
    assert (
        "https://console.cloud.google.com/compute/instanceGroups/details/"
        "us-central1/session-host-main?project=test-project"
    ) in page
    assert "http://10.0.0.1:80" in page
    assert "http://10.0.0.2:80" in page


def test_status_page_uses_fallback_group_for_hosts_without_metadata() -> None:
    rows = [
        (
            SessionHostRecord(
                base_url="http://127.0.0.1:8081",
                availability_zone=None,
            ),
            None,
            "Failed to reach session host: timeout",
        ),
    ]

    page = render_status_page(rows)

    assert "No instance group" in page
    assert "console.cloud.google.com/compute/instanceGroups/details" not in page
