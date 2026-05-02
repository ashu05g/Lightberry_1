import re
from typing import Final

#: Regex to identify sentence-ending punctuation (excludes ellipses).
#: A two-dot terminator ("..") is treated as sentence-ending only when it is exactly two dots.
PUNCTUATION_RE: Final = re.compile(r"(?<!\.)\.\.(?!\.)|(?<!\.)\.(?!\.)|[。!?]")
WORD_RE: Final = re.compile(r"\b\w+\b")

#: Stems (lowercase, no trailing dot) of honorifics and common abbreviations that should not be
#: treated as sentence terminators when followed by ".".
HONORIFIC_ABBREVIATIONS: Final = frozenset(
    {
        # Personal titles
        "mr", "mrs", "ms", "mx", "dr", "prof", "sr", "jr", "st", "fr",
        "rev", "hon", "esq", "messrs", "mmes",
        # Military / political
        "capt", "col", "cmdr", "cdr", "gen", "lt", "maj", "sgt", "cpl",
        "pvt", "adm", "ens", "pres", "gov", "sen", "rep",
        # Academic degrees
        "phd", "md", "ba", "bs", "ma", "llb", "llm", "dds", "dvm",
        # Places / directional
        "mt", "ft", "rd", "ave", "blvd", "hwy",
        # Business
        "co", "inc", "corp", "ltd", "plc",
        # Months
        "jan", "feb", "mar", "apr", "jun", "jul", "aug",
        "sep", "sept", "oct", "nov", "dec",
        # Days
        "mon", "tue", "tues", "wed", "thu", "thur", "thurs",
        "fri", "sat", "sun",
        # Latin / reference
        "etc", "vs", "cf", "viz", "vol", "no", "nos", "pp", "ch",
        "fig", "eq", "eqs", "ref", "refs", "al",
    }
)  # fmt: skip


class SentenceChunker:
    """Chunk the first sentence from a stream and defer remaining text.

    >>> chunker = SentenceChunker()
    >>> chunker.add_text("Hello") is None
    True
    >>> chunker.add_text(" world. How are you?")
    'Hello world.'
    >>> chunker.flush()
    ' How are you?'
    >>> chunker.accumulated_text
    'Hello world. How are you?'
    """

    def __init__(self) -> None:
        """Constructor."""
        self.accumulated_text = ""
        self.offset = 0
        self._emit_offset = 0
        self._has_emitted_first_sentence = False

    def add_text(self, text: str) -> str | None:
        """Add text to the chunker and return the first complete sentence if available.

        Args:
            text: The text to add.

        Returns:
            The first complete sentence when it becomes available, otherwise None.
        """
        self.accumulated_text += text
        if self._has_emitted_first_sentence:
            return None

        pos = self.offset
        while match := PUNCTUATION_RE.search(self.accumulated_text, pos):
            if self._is_abbreviation_dot(match):
                pos = match.end()
                continue
            self.offset = match.end()
            chunk = self.accumulated_text[self._emit_offset : self.offset]
            self._emit_offset = self.offset
            self._has_emitted_first_sentence = True
            return chunk

        self.offset = pos
        return None

    def flush(self) -> str:
        """Flush remaining text as a final chunk."""
        text_to_return = self.accumulated_text[self._emit_offset :]
        self.offset = len(self.accumulated_text)
        self._emit_offset = self.offset
        return text_to_return

    def _is_abbreviation_dot(self, match: re.Match[str]) -> bool:
        """Return True when the dot-based match is part of an honorific, abbreviation, or initial."""
        text = self.accumulated_text
        start = match.start()
        if text[start] != ".":
            return False

        word_start = start
        while word_start > 0 and text[word_start - 1].isalpha():
            word_start -= 1
        word = text[word_start:start]
        if not word:
            return False
        if len(word) == 1:
            return True
        return word.lower() in HONORIFIC_ABBREVIATIONS
