import pytest

from brains_server.utils.elevenlabs_audio_tags import (
    ElevenLabsTagPropagator,
    TaggedSentence,
    parse_audio_tags,
    strip_audio_tags,
)


@pytest.mark.parametrize(
    "tag", ["whisper", "excited", "sigh", "pause", "British accent", "laughs", "pirate voice, dramatic"]
)
def test_parse_individual_audio_tags(tag: str) -> None:
    assert list(parse_audio_tags(f"[{tag}]")) == [TaggedSentence(tags=[tag], text="")]


def test_parse_audio_tags() -> None:
    assert list(parse_audio_tags("[whisper] Hello")) == [
        TaggedSentence(tags=["whisper"], text="Hello"),
    ]
    assert list(parse_audio_tags("[excited][sigh] Hello [pause] world")) == [
        TaggedSentence(tags=["excited", "sigh"], text="Hello"),
        TaggedSentence(tags=["pause"], text="world"),
    ]
    assert list(parse_audio_tags("Hello world")) == [
        TaggedSentence(tags=[], text="Hello world"),
    ]
    assert list(parse_audio_tags("[British accent] Cheerio")) == [
        TaggedSentence(tags=["British accent"], text="Cheerio"),
    ]
    assert list(parse_audio_tags("Hello [pause] world")) == [
        TaggedSentence(tags=[], text="Hello"),
        TaggedSentence(tags=["pause"], text="world"),
    ]
    assert list(parse_audio_tags("[sad][British accent] To be, or not to be... [angry] That is the question!")) == [
        TaggedSentence(tags=["sad", "British accent"], text="To be, or not to be..."),
        TaggedSentence(tags=["angry"], text="That is the question!"),
    ]
    assert list(parse_audio_tags("")) == [TaggedSentence(tags=[], text="")]
    assert list(parse_audio_tags("   ")) == [TaggedSentence(tags=[], text="")]


def test_strip_audio_tags() -> None:
    assert strip_audio_tags("[excited][sigh] Hello [pause] world") == "Hello  world"
    assert strip_audio_tags("[excited][sigh] Hello. [pause] world") == "Hello.  world"
    assert strip_audio_tags("[whisper] Hello") == "Hello"
    assert strip_audio_tags("Hello world") == "Hello world"
    assert strip_audio_tags("[laughs]") == ""
    assert strip_audio_tags("") == ""


def test_elevenlabs_tag_propagator_preserves_leading_tags_across_chunks() -> None:
    propagator = ElevenLabsTagPropagator()

    assert propagator.format_chunk("[excited] Hello.") == "[excited] Hello."
    assert propagator.format_chunk(" How are you?") == "[excited] How are you?"


def test_elevenlabs_tag_propagator_keeps_existing_chunk_tags() -> None:
    propagator = ElevenLabsTagPropagator()

    assert propagator.format_chunk("[excited] Hello.") == "[excited] Hello."
    assert propagator.format_chunk("[calm] I am okay.") == "[calm] I am okay."


def test_elevenlabs_tag_propagator_pirate() -> None:
    propagator = ElevenLabsTagPropagator()

    assert propagator.format_chunk("[pirate voice, dramatic] Arr.") == "[pirate voice, dramatic] Arr."
    assert (
        propagator.format_chunk("[pause] There once be a mighty fine burrito.")
        == "[pirate voice, dramatic][pause] There once be a mighty fine burrito."
    )


@pytest.mark.parametrize("action_tag", ["laugh", "short pause", "cough loudly", "CLEAR   THROAT"])
def test_elevenlabs_tag_propagator_does_not_preserve_action_tags(action_tag: str) -> None:
    propagator = ElevenLabsTagPropagator()

    assert propagator.format_chunk(f"[{action_tag}] Hello.") == f"[{action_tag}] Hello."
    assert propagator.format_chunk("How are you?") == "How are you?"


def test_elevenlabs_tag_propagator_preserves_only_non_action_tags() -> None:
    propagator = ElevenLabsTagPropagator()

    assert propagator.format_chunk("[laugh][excited] Hello.") == "[laugh][excited] Hello."
    assert propagator.format_chunk("How are you?") == "[excited] How are you?"


@pytest.mark.parametrize(
    "second_chunk",
    [
        "How are you?",
        "[calm] How are you?",
    ],
)
def test_elevenlabs_tag_propagator_does_not_invent_tags(second_chunk: str) -> None:
    propagator = ElevenLabsTagPropagator()

    assert propagator.format_chunk("Hello.") == "Hello."
    assert propagator.format_chunk(second_chunk) == second_chunk
