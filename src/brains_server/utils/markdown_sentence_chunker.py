"""Markdown-aware sentence chunker."""

import dataclasses
import re
from collections.abc import Generator
from typing import Final

from brains_server.utils.sentence_chunker import SentenceChunker

#: Regex to detect markdown section headings (e.g., "# Actions", "## Subsection")
SECTION_HEADING_RE: Final = re.compile(r"^#{1,6}\s*(.+)$")


@dataclasses.dataclass
class MarkdownChunk:
    """A chunk of text with its associated markdown section."""

    #: The current section heading (None for content before any heading).
    section: str | None
    #: The sentence content.
    content: str


class MarkdownSentenceChunker:
    """Sentence chunker that tracks markdown sections.

    Processes streaming text and yields chunks tagged with their section. The first complete sentence is emitted
    as soon as possible, while any remaining text is deferred until section transitions or `flush()`.
    Content before any heading has section=None. Content after a heading - for example "# Actions" - has
    section="Actions".
    """

    def __init__(self) -> None:
        """Constructor."""
        self._sentence_chunker = SentenceChunker()
        self._current_section: str | None = None
        self._section_has_content = False
        self._line_buffer = ""
        self._voice_text = ""
        self._full_text = ""

    @property
    def accumulated_text(self) -> str:
        """Return all accumulated text including sections."""
        return self._full_text

    @property
    def voice_accumulated_text(self) -> str:
        """Return accumulated text from the default section only (for TTS)."""
        return self._voice_text.rstrip()

    def add_text(self, text: str) -> Generator[MarkdownChunk]:
        """Add text and yield chunks that are ready with their sections."""
        for char in text:
            self._full_text += char
            self._line_buffer += char

            if char == "\n":
                yield from self._process_complete_line()
            elif not self._line_buffer.startswith("#"):
                yield from self._process_buffered_text()

    def _process_complete_line(self) -> Generator[MarkdownChunk]:
        """Process a complete line (ending with newline)."""
        line_content = self._line_buffer.rstrip("\n")

        if match := SECTION_HEADING_RE.match(line_content):
            if remaining := self._sentence_chunker.flush():
                if self._current_section is None:
                    self._voice_text += remaining
                # Only yield non-whitespace chunks
                if remaining.strip():
                    yield MarkdownChunk(section=self._current_section, content=remaining)
            self._current_section = match.group(1).strip()
            self._section_has_content = False
        else:
            yield from self._process_buffered_text()

        self._line_buffer = ""

    def _process_buffered_text(self) -> Generator[MarkdownChunk]:
        """Process buffered text through the sentence chunker."""
        if not self._line_buffer:
            return

        # Delay processing when the stream currently ends with one or two dots.
        # This prevents prematurely treating the first dot in an ellipsis as a sentence boundary.
        if self._line_buffer.endswith(".") and not self._line_buffer.endswith("..."):
            return

        if sentence := self._sentence_chunker.add_text(self._line_buffer):
            if self._current_section is None:
                self._voice_text += sentence
            self._section_has_content = True
            yield MarkdownChunk(section=self._current_section, content=sentence)

        self._line_buffer = ""

    def flush(self) -> MarkdownChunk | None:
        """Flush any remaining text as a final chunk."""
        if self._line_buffer:
            # Check for a heading that was never terminated by a newline
            if match := SECTION_HEADING_RE.match(self._line_buffer.rstrip("\n")):
                if remaining := self._sentence_chunker.flush():
                    if self._current_section is None:
                        self._voice_text += remaining
                    if remaining.strip():
                        return MarkdownChunk(section=self._current_section, content=remaining)
                self._current_section = match.group(1).strip()
                self._section_has_content = False
                self._line_buffer = ""
            else:
                if sentence := self._sentence_chunker.add_text(self._line_buffer):
                    if self._current_section is None:
                        self._voice_text += sentence
                    self._section_has_content = True
                    self._line_buffer = ""
                    return MarkdownChunk(section=self._current_section, content=sentence)
                self._line_buffer = ""

        if remaining := self._sentence_chunker.flush():
            if self._current_section is None:
                self._voice_text += remaining
            self._section_has_content = True
            return MarkdownChunk(section=self._current_section, content=remaining)
        if self._current_section is not None and not self._section_has_content:
            self._section_has_content = True
            return MarkdownChunk(section=self._current_section, content="")
        return None
