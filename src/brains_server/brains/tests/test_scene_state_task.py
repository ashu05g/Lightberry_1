import datetime

import pytest

from brains_server.brains.message_types import TextualSceneState
from brains_server.brains.scene_state_task import (
    _battery_description,
    _nearby_people_description,
)


class TestBatteryDescription:
    @pytest.mark.parametrize("level", [1.0, 0.51])
    def test_high_at_100_percent(self, level: float) -> None:
        assert _battery_description(level) == "Your battery level is high"

    @pytest.mark.parametrize("level", [0.26, 0.50])
    def test_medium_at_50_percent(self, level: float) -> None:
        assert _battery_description(level) == "Your battery level is medium"

    @pytest.mark.parametrize("level", [0.25, 0.11])
    def test_low_at_25_percent(self, level: float) -> None:
        assert _battery_description(level) == "Your battery level is low"

    @pytest.mark.parametrize("level", [0.1, 0.0])
    def test_critical_at_10_percent(self, level: float) -> None:
        assert (
            _battery_description(level)
            == "Your battery level is critical, you're going to shut off and fall down at any moment"
        )

    def test_critical_at_0_percent(self) -> None:
        assert (
            _battery_description(0.0)
            == "Your battery level is critical, you're going to shut off and fall down at any moment"
        )

    @pytest.mark.parametrize("level", [-0.1, 1.1])
    def test_invalid_above_100_percent(self, level: float) -> None:
        assert _battery_description(level) == "Your battery level isn't being reported correctly"


class TestNearbyPeopleDescription:
    def test_no_one_nearby(self) -> None:
        assert _nearby_people_description([]) == "No one is in front of you"

    def test_one_unidentified_person(self) -> None:
        assert _nearby_people_description([None]) == "1 person is in front of you"

    def test_two_unidentified_people(self) -> None:
        assert _nearby_people_description([None, None]) == "2 people are in front of you"

    def test_one_identified_person(self) -> None:
        assert _nearby_people_description(["Alice"]) == "Alice is in front of you"

    def test_multiple_all_identified(self) -> None:
        result = _nearby_people_description(["Alice", "Bob"])
        assert result.startswith("2 people are in front of you, they are:")
        assert "- Alice" in result
        assert "- Bob" in result

    def test_multiple_some_identified(self) -> None:
        result = _nearby_people_description(["Alice", None, "Bob"])
        assert result.startswith("3 people are in front of you, you recognize 2 of them:")
        assert "- Alice" in result
        assert "- Bob" in result


class TestTextualSceneState:
    def test_change_with_all_fields(self) -> None:
        old_state = TextualSceneState()
        state = TextualSceneState(
            current_date=datetime.date(2026, 1, 1),
            robot_mode="You are standing",
            battery_level="Your battery is full",
            nearby_people="No one is in front of you",
        )
        assert (
            state.changes(old_state)
            == """\
The current date is Thursday, January 1, 2026.
You are standing.
Your battery is full.
No one is in front of you.\
"""
        )

    def empty_compared_to_empty(self) -> None:
        assert TextualSceneState().changes(TextualSceneState()) == ""

    def partial_field_changes(self) -> None:
        assert TextualSceneState(robot_mode="You are standing").changes(TextualSceneState()) == "You are standing."

    def test_equality(self) -> None:
        state1 = TextualSceneState(robot_mode="standing", battery_level="full", nearby_people="none")
        state2 = TextualSceneState(robot_mode="standing", battery_level="full", nearby_people="none")
        assert state1 == state2
        assert state1.changes(state2) == ""

    def test_inequality(self) -> None:
        state1 = TextualSceneState(robot_mode="standing")
        state2 = TextualSceneState(robot_mode="walking")
        assert state1 != state2
        assert state1.changes(state2) == "standing."
