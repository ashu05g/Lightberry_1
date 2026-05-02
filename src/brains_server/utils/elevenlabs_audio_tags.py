"""ElevenLabs V3 audio tag parser.

See <https://elevenlabs.io/blog/v3-audiotags> for information about audio tags.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Final

#: Pattern matching ElevenLabs V3 audio tags like [whisper], [excited], [pause].
_TAG_PATTERN: re.Pattern[str] = re.compile(r"\[([^\[\]]+)\]")
#: For tags that indicate actions (coughing, laughing, etc.) do not preserve them.
_ACTION_TAGS: Final = sorted(("cough", "laugh", "sigh", "sniff", "pause", "clear throat", "exhale", "inhale"))
_ACTION_TAGS_REGEX: Final = re.compile(
    rf"^(?:[\w']+[\s,]+)*(?:{'|'.join(r'[\s,]+'.join(re.escape(part) for part in tag.split()) for tag in _ACTION_TAGS)})(?:[\s,]+[\w']+)*$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class TaggedSentence:
    """Text chunk annotated with ElevenLabs V3 audio tags."""

    #: Audio tags applied to this text chunk.
    #: For example, if the input is `[whisper][excited] Hello`, the text "Hello" would have tags "whisper" and "excited".
    tags: list[str] = field(default_factory=list)

    #: The text content after the tags.
    text: str = ""


def parse_audio_tags(text: str) -> Iterator[TaggedSentence]:
    """Parse ElevenLabs V3 audio tags from a string into tagged text chunks.

    Tags are words wrapped in square brackets (e.g. `[whisper]`, `[excited]`) that precede the text they apply to.
    Consecutive tags are grouped together and associated with the following text until the next tag or end of string.

    >>> list(parse_audio_tags("[excited][sigh] Hello [pause] world"))
    [TaggedSentence(tags=['excited', 'sigh'], text='Hello'), TaggedSentence(tags=['pause'], text='world')]
    >>> list(parse_audio_tags("[laughs]"))
    [TaggedSentence(tags=['laughs'], text='')]

    Args:
        text: Input text potentially containing V3 audio tags.

    Yields:
        Tagged text chunks in order of appearance.
    """
    tags: list[str] = []
    last_end = 0

    for match in _TAG_PATTERN.finditer(text):
        # Text between previous match end and this tag's start.
        preceding_text = text[last_end : match.start()].strip()
        if preceding_text:
            yield TaggedSentence(tags=tags, text=preceding_text)
            tags = []
        tags.append(match.group(1))
        last_end = match.end()

    # Remaining text after the last tag.
    trailing_text = text[last_end:].strip()
    yield TaggedSentence(tags=tags, text=trailing_text)


def strip_audio_tags(text: str) -> str:
    """Remove all ElevenLabs V3 audio tags from a string, leaving the text content intact.

    >>> strip_audio_tags("[excited][sigh] Hello [pause] world")
    'Hello  world'
    >>> strip_audio_tags("[laughs]")
    ''

    Args:
        text: Input text potentially containing V3 audio tags.

    Returns:
        The text with all audio tags removed and whitespace normalized.
    """
    return _TAG_PATTERN.sub("", text).strip()


class ElevenLabsTagPropagator:
    """Propagate leading speech-pattern tags across chunks."""

    def __init__(self) -> None:
        """Constructor."""
        self._leading_tags: list[str] | None = None

    def _extract_preservable_tags(self, chunk: str) -> list[str]:
        """Extract leading tags that should be preserved for later chunks."""
        leading_tags = next(iter(parse_audio_tags(chunk))).tags
        return [tag for tag in leading_tags if not _ACTION_TAGS_REGEX.fullmatch(tag.strip())]

    def format_chunk(self, chunk: str) -> str:
        """Format one speech chunk.

        If the full response starts with speech-pattern audio tags like `[excited]`,
        those tags are prepended to later chunks that do not include explicit leading tags.
        """
        stripped_chunk = chunk.strip()
        if not stripped_chunk:
            return chunk

        chunk_tags = next(iter(parse_audio_tags(stripped_chunk))).tags
        chunk_preservable_tags = [tag for tag in chunk_tags if not _ACTION_TAGS_REGEX.fullmatch(tag.strip())]
        if self._leading_tags is None:
            self._leading_tags = self._extract_preservable_tags(stripped_chunk)
            return stripped_chunk

        if not self._leading_tags or chunk_preservable_tags:
            return stripped_chunk

        formatted_tags = "".join(f"[{tag}]" for tag in self._leading_tags)
        separator = "" if stripped_chunk.startswith("[") else " "
        return f"{formatted_tags}{separator}{stripped_chunk}"
