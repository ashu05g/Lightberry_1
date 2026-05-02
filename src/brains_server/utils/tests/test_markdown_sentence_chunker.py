"""Tests for markdown sentence chunker."""

import pytest

from brains_server.utils.markdown_sentence_chunker import MarkdownChunk, MarkdownSentenceChunker


@pytest.mark.parametrize(
    "first_chunk",
    [
        "Hello world.",
        "Hello world..",
    ],
)
def test_chunks_text_without_sections(first_chunk: str) -> None:
    """Test chunking text without any markdown sections."""
    chunker = MarkdownSentenceChunker()
    chunks = list(chunker.add_text(f"{first_chunk} How are you?"))
    flush = chunker.flush()

    assert chunks == [MarkdownChunk(section=None, content=first_chunk)]
    assert flush == MarkdownChunk(section=None, content=" How are you?")


@pytest.mark.parametrize(
    "chunk",
    [
        "Hello world... How are you?",
        "Hello world...How are you?",
    ],
)
def test_chunks_text_without_sections_and_with_ellipsis(chunk: str) -> None:
    """Test chunking text without any markdown sections and with ellipsis."""
    chunker = MarkdownSentenceChunker()
    chunks = list(chunker.add_text(chunk))
    flush = chunker.flush()

    assert chunks == [MarkdownChunk(section=None, content=chunk)]
    assert flush is None


@pytest.mark.parametrize(
    "chunk",
    [
        "Hello world...",
        "Hello world…",
    ],
)
def test_chunks_text_without_sections_and_with_ellipsis_flush(chunk: str) -> None:
    """Test chunking text without any markdown sections and with ellipsis."""
    chunker = MarkdownSentenceChunker()
    chunks = list(chunker.add_text(chunk))
    flush = chunker.flush()

    assert chunks == []
    assert flush == MarkdownChunk(section=None, content=chunk)


@pytest.mark.parametrize(
    "chunk",
    [
        "Hello world.",
        "Hello world..",
    ],
)
def test_chunks_text_without_sections_and_with_sentence_ending_stream_end(chunk: str) -> None:
    """Emit sentence-ending content when the stream ends without extra trailing text."""
    chunker = MarkdownSentenceChunker()
    chunks = list(chunker.add_text(chunk))
    flush = chunker.flush()

    assert chunks == []
    assert flush == MarkdownChunk(section=None, content=chunk)
    assert chunker.flush() is None


def test_chunks_text_followed_by_section() -> None:
    """Test chunking text with a markdown section."""
    chunker = MarkdownSentenceChunker()
    chunks = list(chunker.add_text("Hello world. How are you?\n# Thoughts\nI'm thinking about the future."))
    flush = chunker.flush()

    assert chunks == [
        MarkdownChunk(section=None, content="Hello world."),
        MarkdownChunk(section=None, content=" How are you?\n"),
    ]
    assert flush == MarkdownChunk(section="Thoughts", content="I'm thinking about the future.")
    assert chunker.flush() is None


@pytest.mark.parametrize(
    "text",
    [
        "# Actions",
        "\n# Actions",
        "# Actions\n",
    ],
)
def test_chunks_text_with_only_section(text: str) -> None:
    """Test chunking text with only a markdown section."""
    chunker = MarkdownSentenceChunker()
    chunks = list(chunker.add_text(text))

    assert chunks == []
    assert chunker.flush() == MarkdownChunk(section="Actions", content="")


def test_detects_section_heading() -> None:
    """Test detection of markdown section headings."""
    chunker = MarkdownSentenceChunker()
    chunks = list(chunker.add_text("Hello.\n\n# Actions\n- wave"))
    flush = chunker.flush()

    assert chunks == [MarkdownChunk(section=None, content="Hello.")]
    assert flush == MarkdownChunk(section="Actions", content="- wave")


def test_streaming_character_by_character() -> None:
    """Test that streaming works correctly character by character."""
    chunker = MarkdownSentenceChunker()
    text = "I'll wave now.\n\n# Actions\n- wave: Wave at the user\n"

    all_chunks = []
    for char in text:
        all_chunks.extend(chunker.add_text(char))
    if flush := chunker.flush():
        all_chunks.append(flush)

    voice_chunks = [c for c in all_chunks if c.section is None]
    assert len(voice_chunks) == 1
    assert voice_chunks[0].content == "I'll wave now."

    action_chunks = [c for c in all_chunks if c.section == "Actions"]
    assert len(action_chunks) == 1
    assert "wave" in action_chunks[0].content


def test_multiple_sections() -> None:
    """Test handling multiple markdown sections."""
    chunker = MarkdownSentenceChunker()
    text = "Hello.\n# Section1\nContent1.\n# Section2\nContent2.\n"
    for char in text:
        _ = list(chunker.add_text(char))
    chunker.flush()

    assert chunker.voice_accumulated_text == "Hello."


@pytest.mark.parametrize(
    ("text", "expected_chunks", "expected_flush"),
    [
        (
            "Dr. Smith said hi. How are you?",
            [MarkdownChunk(section=None, content="Dr. Smith said hi.")],
            MarkdownChunk(section=None, content=" How are you?"),
        ),
        (
            "Mrs. Lee called the Dr. about it. Okay?",
            [MarkdownChunk(section=None, content="Mrs. Lee called the Dr. about it.")],
            MarkdownChunk(section=None, content=" Okay?"),
        ),
        (
            "See e.g. this. Next sentence.",
            [MarkdownChunk(section=None, content="See e.g. this.")],
            MarkdownChunk(section=None, content=" Next sentence."),
        ),
        (
            "J.R.R. Tolkien wrote books. The end.",
            [MarkdownChunk(section=None, content="J.R.R. Tolkien wrote books.")],
            MarkdownChunk(section=None, content=" The end."),
        ),
        (
            "Meet at 9 a.m. tomorrow. Bye.",
            [MarkdownChunk(section=None, content="Meet at 9 a.m. tomorrow.")],
            MarkdownChunk(section=None, content=" Bye."),
        ),
        (
            "Apple Inc. grew fast. Really.",
            [MarkdownChunk(section=None, content="Apple Inc. grew fast.")],
            MarkdownChunk(section=None, content=" Really."),
        ),
    ],
)
def test_honorifics_do_not_split_sentences(
    text: str, expected_chunks: list[MarkdownChunk], expected_flush: MarkdownChunk
) -> None:
    """Honorifics and common abbreviations should not create premature sentence boundaries."""
    chunker = MarkdownSentenceChunker()
    chunks = list(chunker.add_text(text))
    flush = chunker.flush()

    assert chunks == expected_chunks
    assert flush == expected_flush


def test_honorific_ambiguous_flush_only() -> None:
    """Text that looks like just an honorific never emits a streaming chunk but is preserved on flush."""
    chunker = MarkdownSentenceChunker()
    chunks = list(chunker.add_text("Mr. Smith"))
    flush = chunker.flush()

    assert chunks == []
    assert flush == MarkdownChunk(section=None, content="Mr. Smith")


def test_honorific_character_by_character_with_section() -> None:
    """Character-by-character streaming with honorifics followed by a section heading."""
    chunker = MarkdownSentenceChunker()
    text = "Mr. Jones waved.\n# Actions\n- wave\n"

    all_chunks: list[MarkdownChunk] = []
    for char in text:
        all_chunks.extend(chunker.add_text(char))
    if flush := chunker.flush():
        all_chunks.append(flush)

    voice_chunks = [c for c in all_chunks if c.section is None]
    assert len(voice_chunks) == 1
    assert voice_chunks[0].content == "Mr. Jones waved."

    action_chunks = [c for c in all_chunks if c.section == "Actions"]
    assert len(action_chunks) == 1
    assert "wave" in action_chunks[0].content

    assert chunker.voice_accumulated_text == "Mr. Jones waved."


def test_honorific_character_by_character_multi_sentence() -> None:
    """Character-by-character streaming with honorifics across multiple voice sentences and a section."""
    chunker = MarkdownSentenceChunker()
    text = "Visit Mt. Everest. It's tall.\n# Thoughts\nCool."

    all_chunks: list[MarkdownChunk] = []
    for char in text:
        all_chunks.extend(chunker.add_text(char))
    if flush := chunker.flush():
        all_chunks.append(flush)

    voice_chunks = [c for c in all_chunks if c.section is None]
    assert len(voice_chunks) >= 1
    assert voice_chunks[0].content == "Visit Mt. Everest."
    assert chunker.voice_accumulated_text == "Visit Mt. Everest. It's tall."

    thought_chunks = [c for c in all_chunks if c.section == "Thoughts"]
    assert any("Cool." in c.content for c in thought_chunks)


def test_honorific_streamed_across_add_text_boundaries() -> None:
    """Honorific dots that span add_text() calls still don't produce a false boundary."""
    chunker = MarkdownSentenceChunker()

    chunks: list[MarkdownChunk] = []
    chunks.extend(chunker.add_text("Dr"))
    chunks.extend(chunker.add_text(". "))
    chunks.extend(chunker.add_text("Smith went home. "))
    chunks.extend(chunker.add_text("Next."))
    flush = chunker.flush()

    assert chunks == [MarkdownChunk(section=None, content="Dr. Smith went home.")]
    assert flush == MarkdownChunk(section=None, content=" Next.")
