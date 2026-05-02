"""A small container for tracking recent speech time segments, the text spoken within them, and querying membership / overlap."""

import dataclasses


@dataclasses.dataclass
class TimestampedText:
    """A piece of text tagged with the time at which it finished being spoken."""

    #: The spoken text.
    text: str
    #: Clock time at which `text` finished being spoken.
    end_time: float


@dataclasses.dataclass
class SpeechSegment:
    """A closed speech segment: `[start, end]` time window and the timestamped text pieces spoken within it."""

    #: Start time of the segment.
    start: float
    #: End time of the segment.
    end: float
    #: Text pieces spoken during the segment, in the order they finished being spoken.
    timestamped_text: list[TimestampedText] = dataclasses.field(default_factory=list)

    def text_before(self, end_time: float) -> str:
        """Return the concatenation of every text piece that finished being spoken at or before `end_time`.

        Args:
            end_time: Upper bound (inclusive) on each piece's `end_time`, in the same clock used to open the
                segment.

        Returns:
            The concatenated text of all matching pieces, in speaking order.
        """
        return "".join(piece.text for piece in self.timestamped_text if piece.end_time <= end_time)


@dataclasses.dataclass
class SpeechSegments:
    """Tracks recent `[start, end]` speech segments along with the timestamped text spoken within each one.

    All times are in the caller's chosen clock (must be consistent across calls on a given instance).
    At most `max_segments` closed segments are retained; older segments are dropped. A single segment may be
    open (has a start but no end yet); `contains` and `overlap_seconds` treat it as extending indefinitely.
    Text is appended to the currently-open segment via `append_text` and frozen onto the segment when it closes.
    """

    #: Maximum number of closed segments to retain. Oldest entries are dropped when exceeded.
    max_segments: int = 3
    #: Closed segments, oldest first.
    closed_segments: list[SpeechSegment] = dataclasses.field(default_factory=list)
    #: Start time of the currently-open segment, or `None` if no segment is open.
    open_start: float | None = None
    #: Timestamped text pieces accumulated on the currently-open segment. Reset whenever a new segment is
    #: opened or closed.
    open_timestamped_text: list[TimestampedText] = dataclasses.field(default_factory=list)

    def open(self, start: float) -> None:
        """Open a new segment starting at `start`.

        If a segment is already open, it is defensively closed at `start` before the new one begins.
        """
        if self.open_start is not None:
            self.close(start)
        self.open_start = start
        self.open_timestamped_text = []

    def close(self, end: float) -> None:
        """Close the currently-open segment at `end`, freezing its accumulated text onto the segment."""
        if self.open_start is None:
            return
        self.closed_segments.append(
            SpeechSegment(start=self.open_start, end=end, timestamped_text=self.open_timestamped_text)
        )
        overflow = len(self.closed_segments) - self.max_segments
        if overflow > 0:
            del self.closed_segments[0:overflow]
        self.open_start = None
        self.open_timestamped_text = []

    def append_text(self, text: str, end_time: float) -> None:
        """Append `text` to the currently-open segment, tagged with the time it finished being spoken.

        Args:
            text: The text that finished being spoken.
            end_time: Clock time at which `text` finished being spoken.

        No-op if no segment is open or `text` is empty.
        """
        if self.open_start is None or not text:
            return
        self.open_timestamped_text.append(TimestampedText(text=text, end_time=end_time))

    def get_segment_containing_time(self, time: float) -> SpeechSegment | None:
        """Get the segment containing `time`, or `None` if no segment contains `time`.

        An open segment is treated as unbounded: any `time >= open_start` counts.

        Returns:
            The segment containing `time`, or `None` if no segment contains `time`.
        """
        if self.open_start is not None and time >= self.open_start:
            return SpeechSegment(start=self.open_start, end=float("inf"), timestamped_text=self.open_timestamped_text)
        for segment in self.closed_segments:
            if segment.start <= time <= segment.end:
                return segment
        return None

    def overlap_seconds(self, range_start: float, range_end: float) -> float:
        """Total duration within `[range_start, range_end]` that intersects any tracked segment.

        Returns:
            The total duration within `[range_start, range_end]` that intersects any tracked segment.
            An open segment is treated as extending through `range_end`. Returns `0.0` if the range is empty
            (`range_end <= range_start`).
        """
        if range_end <= range_start:
            return 0.0
        total = 0.0
        for segment in self.closed_segments:
            overlap = min(segment.end, range_end) - max(segment.start, range_start)
            if overlap > 0:
                total += overlap
        if self.open_start is not None:
            overlap = range_end - max(self.open_start, range_start)
            if overlap > 0:
                total += overlap
        return total
