import pytest

from brains_server.utils.speech_segments import SpeechSegment, SpeechSegments, TimestampedText


def test_open_close_records_closed_segment() -> None:
    """A closed segment is appended in order after open/close."""
    segments = SpeechSegments(max_segments=3)
    segments.open(1.0)
    segments.close(2.0)
    assert segments.closed_segments == [SpeechSegment(start=1.0, end=2.0, timestamped_text=[])]
    assert segments.open_start is None
    assert segments.open_timestamped_text == []


def test_open_without_close_leaves_segment_open() -> None:
    """An open segment is tracked via `open_start`."""
    segments = SpeechSegments(max_segments=3)
    segments.open(5.0)
    assert segments.open_start == 5.0
    assert segments.closed_segments == []


def test_reopening_closes_previous_segment() -> None:
    """Opening while already open defensively closes the prior segment."""
    segments = SpeechSegments(max_segments=3)
    segments.open(1.0)
    segments.append_text("hello", end_time=2.5)
    segments.open(3.0)
    assert segments.closed_segments == [
        SpeechSegment(start=1.0, end=3.0, timestamped_text=[TimestampedText(text="hello", end_time=2.5)]),
    ]
    assert segments.open_start == 3.0
    assert segments.open_timestamped_text == []


def test_close_without_open_is_noop() -> None:
    """Close is a no-op when there is no open segment."""
    segments = SpeechSegments(max_segments=3)
    segments.close(1.0)
    assert segments.closed_segments == []
    assert segments.open_start is None


def test_oldest_segment_dropped_when_full() -> None:
    """Closed segments beyond `max_segments` are dropped oldest-first."""
    segments = SpeechSegments(max_segments=2)
    segments.open(0.0)
    segments.close(1.0)
    segments.open(2.0)
    segments.close(3.0)
    segments.open(4.0)
    segments.close(5.0)
    assert segments.closed_segments == [
        SpeechSegment(start=2.0, end=3.0, timestamped_text=[]),
        SpeechSegment(start=4.0, end=5.0, timestamped_text=[]),
    ]


def test_append_text_accumulates_on_open_segment() -> None:
    """`append_text` accumulates timestamped pieces on the open segment and freezes them on close."""
    segments = SpeechSegments(max_segments=3)
    segments.open(0.0)
    segments.append_text("hel", end_time=0.1)
    segments.append_text("lo ", end_time=0.2)
    segments.append_text("world", end_time=0.3)
    assert segments.open_timestamped_text == [
        TimestampedText(text="hel", end_time=0.1),
        TimestampedText(text="lo ", end_time=0.2),
        TimestampedText(text="world", end_time=0.3),
    ]
    segments.close(1.0)
    assert segments.closed_segments == [
        SpeechSegment(
            start=0.0,
            end=1.0,
            timestamped_text=[
                TimestampedText(text="hel", end_time=0.1),
                TimestampedText(text="lo ", end_time=0.2),
                TimestampedText(text="world", end_time=0.3),
            ],
        ),
    ]
    assert segments.open_timestamped_text == []


def test_append_text_is_noop_when_no_segment_open() -> None:
    """`append_text` has no effect when there is no open segment."""
    segments = SpeechSegments(max_segments=3)
    segments.append_text("dropped", end_time=1.0)
    assert segments.open_timestamped_text == []
    assert segments.closed_segments == []


def test_append_text_ignores_empty_strings() -> None:
    """Appending an empty string does not alter the open segment."""
    segments = SpeechSegments(max_segments=3)
    segments.open(0.0)
    segments.append_text("keep", end_time=0.5)
    segments.append_text("", end_time=0.6)
    assert segments.open_timestamped_text == [TimestampedText(text="keep", end_time=0.5)]


def test_new_open_clears_previous_open_text() -> None:
    """Starting a fresh segment resets the open text buffer."""
    segments = SpeechSegments(max_segments=3)
    segments.open(0.0)
    segments.append_text("first", end_time=0.5)
    segments.close(1.0)
    segments.open(2.0)
    assert segments.open_timestamped_text == []


def test_speech_segment_text_before_returns_matching_pieces() -> None:
    """`text_before` concatenates pieces whose `end_time` is at or before the cutoff."""
    segment = SpeechSegment(
        start=0.0,
        end=5.0,
        timestamped_text=[
            TimestampedText(text="hel", end_time=1.0),
            TimestampedText(text="lo ", end_time=2.0),
            TimestampedText(text="world", end_time=3.0),
        ],
    )
    assert segment.text_before(0.5) == ""
    assert segment.text_before(1.0) == "hel"
    assert segment.text_before(2.0) == "hello "
    assert segment.text_before(2.5) == "hello "
    assert segment.text_before(3.0) == "hello world"
    assert segment.text_before(10.0) == "hello world"


def test_speech_segment_text_before_empty_segment_is_empty_string() -> None:
    """A segment with no timestamped text yields an empty result regardless of cutoff."""
    segment = SpeechSegment(start=0.0, end=1.0, timestamped_text=[])
    assert segment.text_before(0.0) == ""
    assert segment.text_before(100.0) == ""


def test_contains_matches_closed_segments_inclusive_on_both_ends() -> None:
    """`contains` includes both endpoints of closed segments."""
    segments = SpeechSegments(max_segments=3)
    segments.open(1.0)
    segments.close(2.0)
    assert segments.get_segment_containing_time(1.0)
    assert segments.get_segment_containing_time(1.5)
    assert segments.get_segment_containing_time(2.0)
    assert not segments.get_segment_containing_time(0.99)
    assert not segments.get_segment_containing_time(2.01)


def test_contains_open_segment_is_unbounded() -> None:
    """An open segment matches any time at or after its start."""
    segments = SpeechSegments(max_segments=3)
    segments.open(10.0)
    assert not segments.get_segment_containing_time(9.9)
    assert segments.get_segment_containing_time(10.0)
    assert segments.get_segment_containing_time(1_000_000.0)


def test_contains_across_multiple_segments() -> None:
    """`contains` considers every retained segment."""
    segments = SpeechSegments(max_segments=3)
    segments.open(0.0)
    segments.close(1.0)
    segments.open(5.0)
    segments.close(6.0)
    assert segments.get_segment_containing_time(0.5)
    assert segments.get_segment_containing_time(5.5)
    assert not segments.get_segment_containing_time(3.0)


def test_overlap_seconds_empty_range_is_zero() -> None:
    """An inverted or zero-width range yields zero overlap."""
    segments = SpeechSegments(max_segments=3)
    segments.open(0.0)
    segments.close(10.0)
    assert segments.overlap_seconds(5.0, 5.0) == 0.0
    assert segments.overlap_seconds(5.0, 4.0) == 0.0


def test_overlap_seconds_range_fully_inside_segment() -> None:
    """A query range fully inside a segment yields its own duration."""
    segments = SpeechSegments(max_segments=3)
    segments.open(0.0)
    segments.close(10.0)
    assert segments.overlap_seconds(2.0, 5.0) == pytest.approx(3.0)


def test_overlap_seconds_range_partially_overlaps_segment() -> None:
    """Partial overlap returns only the intersecting portion."""
    segments = SpeechSegments(max_segments=3)
    segments.open(0.0)
    segments.close(10.0)
    assert segments.overlap_seconds(-5.0, 4.0) == pytest.approx(4.0)
    assert segments.overlap_seconds(8.0, 12.0) == pytest.approx(2.0)


def test_overlap_seconds_range_disjoint_from_segments_is_zero() -> None:
    """No overlap yields zero."""
    segments = SpeechSegments(max_segments=3)
    segments.open(0.0)
    segments.close(1.0)
    assert segments.overlap_seconds(5.0, 10.0) == 0.0


def test_overlap_seconds_sums_across_segments() -> None:
    """Overlap is summed across all matching segments."""
    segments = SpeechSegments(max_segments=3)
    segments.open(0.0)
    segments.close(2.0)
    segments.open(4.0)
    segments.close(6.0)
    assert segments.overlap_seconds(1.0, 5.0) == pytest.approx(2.0)


def test_overlap_seconds_includes_open_segment_bounded_by_range_end() -> None:
    """An open segment contributes from its start up to the range end."""
    segments = SpeechSegments(max_segments=3)
    segments.open(10.0)
    assert segments.overlap_seconds(12.0, 15.0) == pytest.approx(3.0)
    assert segments.overlap_seconds(8.0, 11.0) == pytest.approx(1.0)
    assert segments.overlap_seconds(5.0, 9.0) == 0.0
