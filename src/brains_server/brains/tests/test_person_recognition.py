"""Tests for person recognition helper and state models."""

from brains_server.brains.person_recognition import IdentifiedPerson, PersonRecognitionTaskState


class TestIdentifiedPerson:
    def test_without_name(self) -> None:
        person = IdentifiedPerson(track_id=1, timestamp_ns=0, person_id="abc-123", full_name=None)
        assert person.person_id == "abc-123"
        assert person.full_name is None
        assert person.display_name is None

    def test_with_name(self) -> None:
        person = IdentifiedPerson(
            track_id=1,
            timestamp_ns=100,
            person_id="abc-123",
            full_name="John Smith",
        )
        assert person.person_id == "abc-123"
        assert person.full_name == "John Smith"
        assert person.display_name == "John Smith"


class TestPersonRecognitionTaskState:
    def test_initial_identified_tracks(self) -> None:
        state = PersonRecognitionTaskState()
        assert state.identified_tracks == {}
