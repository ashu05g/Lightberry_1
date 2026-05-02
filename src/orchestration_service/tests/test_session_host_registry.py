"""Tests for session host registry and packing selection."""

import pytest

from orchestration_service.session_host_registry import (
    SessionHostRecord,
    SessionHostRegistry,
    pick_session_host_packed,
)


def test_registry_allows_empty_hosts() -> None:
    registry = SessionHostRegistry(())
    assert registry.all_hosts() == ()


def test_hosts_for_robot_with_empty_hosts_is_empty() -> None:
    registry = SessionHostRegistry(())
    assert registry.hosts_for_robot_availability_zone(None) == ()
    assert registry.hosts_for_robot_availability_zone("us-central1-a") == ()


def test_update_hosts_replaces_pool() -> None:
    registry = SessionHostRegistry((SessionHostRecord("http://old", None),))
    registry.update_hosts((SessionHostRecord("http://new", "us-central1-a"),))
    assert registry.all_hosts() == (SessionHostRecord("http://new", "us-central1-a"),)


def test_hosts_for_robot_prefers_same_availability_zone() -> None:
    registry = SessionHostRegistry(
        (
            SessionHostRecord("http://east", "us-east1-a"),
            SessionHostRecord("http://central", "us-central1-a"),
        ),
    )
    hosts = registry.hosts_for_robot_availability_zone("us-central1-a")
    assert hosts == (SessionHostRecord("http://central", "us-central1-a"),)


def test_hosts_for_robot_falls_back_to_same_region() -> None:
    registry = SessionHostRegistry(
        (
            SessionHostRecord("http://east", "us-east1-a"),
            SessionHostRecord("http://central-a", "us-central1-a"),
            SessionHostRecord("http://central-b", "us-central1-b"),
        ),
    )
    hosts = registry.hosts_for_robot_availability_zone("us-central1-c")
    assert set(hosts) == {
        SessionHostRecord("http://central-a", "us-central1-a"),
        SessionHostRecord("http://central-b", "us-central1-b"),
    }


def test_hosts_for_robot_when_zone_unspecified_is_all_hosts() -> None:
    registry = SessionHostRegistry(
        (
            SessionHostRecord("http://a", None),
            SessionHostRecord("http://b", None),
        ),
    )
    assert registry.hosts_for_robot_availability_zone(None) == registry.all_hosts()


def test_pick_packed_prefers_fullest_under_threshold() -> None:
    host_a = SessionHostRecord("http://a", None)
    host_b = SessionHostRecord("http://b", None)
    chosen = pick_session_host_packed(
        candidates=(host_a, host_b),
        session_count_by_url={"http://a": 3, "http://b": 7},
        max_sessions_per_host=10,
    )
    assert chosen == host_b


def test_pick_packed_prefers_lower_id_when_counts_equal_under_threshold() -> None:
    host_a = SessionHostRecord("http://a", None)
    host_b = SessionHostRecord("http://b", None)
    chosen = pick_session_host_packed(
        candidates=(host_b, host_a),
        session_count_by_url={"http://a": 5, "http://b": 5},
        max_sessions_per_host=10,
    )
    assert chosen == host_a


def test_pick_packed_when_all_at_threshold_uses_least_loaded() -> None:
    host_a = SessionHostRecord("http://a", None)
    host_b = SessionHostRecord("http://b", None)
    chosen = pick_session_host_packed(
        candidates=(host_a, host_b),
        session_count_by_url={"http://a": 12, "http://b": 10},
        max_sessions_per_host=10,
    )
    assert chosen == host_b


def test_pick_packed_requires_candidates() -> None:
    with pytest.raises(ValueError, match="At least one candidate"):
        pick_session_host_packed(candidates=(), session_count_by_url={}, max_sessions_per_host=10)


def test_recorded_assignments() -> None:
    registry = SessionHostRegistry((SessionHostRecord("http://h", None),))
    registry.record_session_assignment("sess_1", "http://h")
    assert registry.recorded_assignments() == {"sess_1": "http://h"}
    assert registry.host_base_url_for_session("sess_1") == "http://h"


def test_instance_group_manager_ids_are_unique_and_stable() -> None:
    registry = SessionHostRegistry(
        (
            SessionHostRecord("http://a", "us-central1-a", instance_group_manager_id=101),
            SessionHostRecord("http://b", "us-central1-b", instance_group_manager_id=202),
            SessionHostRecord("http://c", "us-central1-c", instance_group_manager_id=101),
            SessionHostRecord("http://local", None),
        ),
    )
    assert registry.instance_group_manager_ids() == (101, 202)


def test_recorded_assignments_respects_maximum_size() -> None:
    registry = SessionHostRegistry(
        (SessionHostRecord("http://h", None),),
        _max_recorded_assignments=2,
    )
    registry.record_session_assignment("sess_1", "http://h")
    registry.record_session_assignment("sess_2", "http://h")
    registry.record_session_assignment("sess_3", "http://h")
    assert registry.recorded_assignments() == {
        "sess_2": "http://h",
        "sess_3": "http://h",
    }


def test_reconcile_recorded_assignments_removes_stale_sessions() -> None:
    registry = SessionHostRegistry((SessionHostRecord("http://h", None),))
    registry.record_session_assignment("sess_1", "http://h")
    registry.record_session_assignment("sess_2", "http://h")
    registry.reconcile_recorded_assignments({"sess_2"})
    assert registry.recorded_assignments() == {"sess_2": "http://h"}


def test_registry_requires_positive_recorded_assignment_capacity() -> None:
    with pytest.raises(ValueError, match="max recorded assignments must be positive"):
        SessionHostRegistry(
            (SessionHostRecord("http://h", None),),
            _max_recorded_assignments=0,
        )
