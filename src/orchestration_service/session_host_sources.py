"""Resolve session hosts from CLI or GCP discovery (mutually exclusive)."""

from orchestration_service.gcp_session_host_discovery import discover_session_hosts_via_instance_groups
from orchestration_service.session_host_registry import SessionHostRecord


async def resolve_session_host_records(
    *,
    cli_session_host_base_urls: list[str],
    running_on_gcp: bool,
    session_host_instance_group_prefix: str,
    session_host_http_port: int,
) -> list[SessionHostRecord]:
    """Build the list of session hosts for the orchestrator.

    If `cli_session_host_base_urls` is non-empty, those URLs are used and GCP discovery is not run. Otherwise, when
    `running_on_gcp` is True, session hosts are discovered via the Compute Engine API. The caller should reject the
    empty-CLI, non-GCP case before calling.

    Args:
        cli_session_host_base_urls: Static session host base URLs from the CLI.
        running_on_gcp: Whether the process is running on GCP (used only when CLI URLs are empty).
        session_host_instance_group_prefix: Managed instance group name prefix for discovery.
        session_host_http_port: TCP port for discovered hosts.

    Returns:
        Deduplicated session host records (by base URL), sorted by base URL.
    """
    if cli_session_host_base_urls:
        merged: dict[str, SessionHostRecord] = {}
        for url in cli_session_host_base_urls:
            normalized = url.rstrip("/")
            merged[normalized] = SessionHostRecord(base_url=normalized, availability_zone=None)
        return sorted(merged.values(), key=lambda record: record.base_url)

    if running_on_gcp:
        return await discover_session_hosts_via_instance_groups(
            instance_group_prefix=session_host_instance_group_prefix,
            http_port=session_host_http_port,
        )

    return []
