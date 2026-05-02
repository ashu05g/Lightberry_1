"""Session host pool, zone-aware filtering, and pack-to-threshold host selection."""

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import Final


def _region_from_availability_zone(availability_zone: str) -> str:
    """Derive a GCP region id from a zone id (e.g. `us-central1-a` -> `us-central1`)."""
    parts = availability_zone.rsplit("-", 1)
    if len(parts) == 2 and len(parts[1]) <= 2:
        return parts[0]
    return availability_zone


@dataclass(frozen=True, slots=True)
class SessionHostRecord:
    """One reachable session host endpoint and optional placement metadata."""

    #: Base URL for HTTP calls (e.g. `http://10.0.0.5` or `http://127.0.0.1:8081`).
    base_url: str
    #: GCP availability zone (e.g. `us-central1-a`), or None when unknown (local CLI).
    availability_zone: str | None
    #: Managed instance group manager id for this host, or None when unknown.
    instance_group_manager_id: int | None = None
    #: Managed instance group name, or None when unknown.
    instance_group_name: str | None = None
    #: Managed instance group location (zone/region), or None when unknown.
    instance_group_location: str | None = None
    #: GCP project id for the managed instance group, or None when unknown.
    gcp_project_id: str | None = None
    #: External IPv4 address for robots to connect directly, or None when unknown.
    external_ip_v4: str | None = None
    #: External IPv6 address for robots to connect directly, or None when unknown.
    external_ip_v6: str | None = None


#: Default cap on sessions per host before the orchestrator prefers other hosts (overflow uses least loaded).
_DEFAULT_MAX_SESSIONS_PER_HOST: Final[int] = 10

#: Maximum number of recorded assignments kept for status/debugging.
_DEFAULT_MAX_RECORDED_ASSIGNMENTS: Final[int] = 2_000


def pick_session_host_packed(
    *,
    candidates: Sequence[SessionHostRecord],
    session_count_by_url: Mapping[str, int],
    max_sessions_per_host: int = _DEFAULT_MAX_SESSIONS_PER_HOST,
) -> SessionHostRecord:
    """Pick a host by packing: prefer the fullest host still under the threshold.

    Among candidates with fewer than `max_sessions_per_host` sessions, chooses the one with the **highest** current
    session count. If every candidate is at or above the threshold, chooses the one with the **lowest** count
    (overflow).

    Args:
        candidates: Hosts to choose from (typically zone-filtered).
        session_count_by_url: Reported `len(/list)` per host base URL; missing URLs count as 0.
        max_sessions_per_host: Soft cap before spilling to other hosts.

    Returns:
        The chosen host record.

    Raises:
        ValueError: `candidates` is empty.
    """
    if not candidates:
        raise ValueError("At least one candidate session host is required")

    def count_for(host: SessionHostRecord) -> int:
        return session_count_by_url.get(host.base_url, 0)

    under_capacity = [host for host in candidates if count_for(host) < max_sessions_per_host]
    if under_capacity:
        # Prefer highest load (pack); break ties with lexicographically smallest URL for stability.
        return min(under_capacity, key=lambda host: (-count_for(host), host.base_url))
    return min(candidates, key=lambda host: (count_for(host), host.base_url))


@dataclass
class SessionHostRegistry:
    """Tracks session hosts, assignments, and zone-aware candidate sets."""

    _hosts: tuple[SessionHostRecord, ...]
    _session_id_to_host_base_url: OrderedDict[str, str] = field(default_factory=OrderedDict)
    _max_recorded_assignments: int = _DEFAULT_MAX_RECORDED_ASSIGNMENTS

    def __post_init__(self) -> None:
        """Validate host list."""
        if self._max_recorded_assignments < 1:
            raise ValueError("max recorded assignments must be positive")

    def all_hosts(self) -> tuple[SessionHostRecord, ...]:
        """Return configured session hosts."""
        return self._hosts

    def update_hosts(self, hosts: tuple[SessionHostRecord, ...]) -> None:
        """Replace the configured session host pool."""
        self._hosts = hosts

    def instance_group_manager_ids(self) -> tuple[int, ...]:
        """Return unique managed instance group manager ids for the configured hosts."""
        return tuple(
            dict.fromkeys(
                host.instance_group_manager_id for host in self._hosts if host.instance_group_manager_id is not None
            ),
        )

    def hosts_for_robot_availability_zone(
        self,
        robot_availability_zone: str | None,
    ) -> tuple[SessionHostRecord, ...]:
        """Return session hosts to consider for a robot, preferring same zone then same region.

        Args:
            robot_availability_zone: Optional GCP-style zone near the robot (e.g. `us-central1-a`).

        Returns:
            Hosts filtered by placement when zones are known; otherwise all configured hosts.
        """
        if robot_availability_zone is None:
            return self._hosts

        if same_zone := tuple(host for host in self._hosts if host.availability_zone == robot_availability_zone):
            return same_zone

        robot_region = _region_from_availability_zone(robot_availability_zone)
        if same_region := tuple(
            host
            for host in self._hosts
            if host.availability_zone is not None
            and _region_from_availability_zone(host.availability_zone) == robot_region
        ):
            return same_region

        return self._hosts

    def record_session_assignment(self, session_id: str, host_base_url: str) -> None:
        """Record which host accepted a new session (after the session host returns success)."""
        if session_id in self._session_id_to_host_base_url:
            self._session_id_to_host_base_url.move_to_end(session_id)
        self._session_id_to_host_base_url[session_id] = host_base_url
        while len(self._session_id_to_host_base_url) > self._max_recorded_assignments:
            self._session_id_to_host_base_url.popitem(last=False)

    def host_base_url_for_session(self, session_id: str) -> str | None:
        """Return the host base URL recorded for a session id, if any."""
        return self._session_id_to_host_base_url.get(session_id)

    def reconcile_recorded_assignments(self, active_session_ids: AbstractSet[str]) -> None:
        """Drop recorded assignments that no longer appear in active session host process lists."""
        stale_session_ids = [
            session_id for session_id in self._session_id_to_host_base_url if session_id not in active_session_ids
        ]
        for session_id in stale_session_ids:
            del self._session_id_to_host_base_url[session_id]

    def recorded_assignments(self) -> dict[str, str]:
        """Return a copy of session ids to host base URLs recorded at create time."""
        return dict(self._session_id_to_host_base_url)
