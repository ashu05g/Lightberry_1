import pytest

from brains_server.utils.sentence_chunker import SentenceChunker


@pytest.mark.parametrize(
    ("inputs", "expected_chunks", "expected_flush"),
    [
        (["Hello world."], ["Hello world."], ""),
        (["One. Two!"], ["One."], " Two!"),
        (
            ["了解です、五歩前進します…ぶつからないように低速で行きますね。近すぎたら「ストップ」と言ってください。"],
            [
                "了解です、五歩前進します…ぶつからないように低速で行きますね。",
            ],
            "近すぎたら「ストップ」と言ってください。",
        ),
        (["No punctuation"], [], "No punctuation"),
        (["Hello ", "world."], ["Hello world."], ""),
        (["H", "e", "l", "l", "o", " ", "w", "o", "r", "l", "d", "."], ["Hello world."], ""),
        (["One.", " Two", "?"], ["One."], " Two?"),
        (["One...", " Two", "?"], ["One... Two?"], ""),
        (["A!", " B.", " C"], ["A!"], " B. C"),
        # Honorifics mid-sentence should not create a premature boundary.
        (["Dr. Smith went home. Hi."], ["Dr. Smith went home."], " Hi."),
        (["Mr. Jones left."], ["Mr. Jones left."], ""),
        (["Mrs. Lee called. OK."], ["Mrs. Lee called."], " OK."),
        (["Ms. Kay arrived. Good."], ["Ms. Kay arrived."], " Good."),
        (["Mx. Quinn spoke. Done."], ["Mx. Quinn spoke."], " Done."),
        (["Prof. Kim teaches."], ["Prof. Kim teaches."], ""),
        (["St. Louis is a city. Visit it."], ["St. Louis is a city."], " Visit it."),
        (["Fr. Brown blessed them. Amen."], ["Fr. Brown blessed them."], " Amen."),
        (["Capt. Ahab sailed. He returned."], ["Capt. Ahab sailed."], " He returned."),
        (["Col. Mustard knew. Really."], ["Col. Mustard knew."], " Really."),
        (["Rev. Lovejoy spoke. Amen."], ["Rev. Lovejoy spoke."], " Amen."),
        (["Lt. Dan arrived. Quickly."], ["Lt. Dan arrived."], " Quickly."),
        (["Sgt. Pepper played. Loud."], ["Sgt. Pepper played."], " Loud."),
        (["Gen. Grant won. Peace."], ["Gen. Grant won."], " Peace."),
        (["Sen. Doe voted yes. Final."], ["Sen. Doe voted yes."], " Final."),
        (["Gov. Ross resigned. Shock."], ["Gov. Ross resigned."], " Shock."),
        # Case-insensitive honorific detection.
        (["dr. smith went home. hi."], ["dr. smith went home."], " hi."),
        (["DR. SMITH WENT HOME. HI."], ["DR. SMITH WENT HOME."], " HI."),
        # Initials and multi-dot abbreviations (single-letter rule).
        (["J.R.R. Tolkien wrote books."], ["J.R.R. Tolkien wrote books."], ""),
        (["U.S.A. is big. Very big."], ["U.S.A. is big."], " Very big."),
        (["See e.g. the docs. End."], ["See e.g. the docs."], " End."),
        (["Use i.e. this. Next."], ["Use i.e. this."], " Next."),
        (["We meet at 9 a.m. today. Thanks."], ["We meet at 9 a.m. today."], " Thanks."),
        (["Call at 5 p.m. sharp. Bye."], ["Call at 5 p.m. sharp."], " Bye."),
        # Other abbreviations.
        (["Use etc. and more. Done."], ["Use etc. and more."], " Done."),
        (["Mt. Everest is tall. Climb it."], ["Mt. Everest is tall."], " Climb it."),
        (["Apple Inc. is big. Really."], ["Apple Inc. is big."], " Really."),
        (["See Vol. 3 for more. Fin."], ["See Vol. 3 for more."], " Fin."),
        (["See Fig. 2 above. Move on."], ["See Fig. 2 above."], " Move on."),
        (["Meet on Mon. at noon. OK."], ["Meet on Mon. at noon."], " OK."),
        (["Born in Jan. 1999. Really."], ["Born in Jan. 1999."], " Really."),
        (["Einstein et al. wrote this. Cite it."], ["Einstein et al. wrote this."], " Cite it."),
        (["Compare vs. the other. Choose."], ["Compare vs. the other."], " Choose."),
        # Ambiguous honorifics without a terminating sentence: stream returns nothing, flush
        # returns everything so the text is never dropped.
        (["Dr."], [], "Dr."),
        (["Mr. Smith"], [], "Mr. Smith"),
        (["Prof."], [], "Prof."),
        (["J.R.R."], [], "J.R.R."),
        # Honorifics delivered across add_text() boundaries.
        (["Dr", ". Smith went home.", " Next."], ["Dr. Smith went home."], " Next."),
        (["Mr", ".", " Jones left. OK."], ["Mr. Jones left."], " OK."),
        # Character-by-character streaming with honorific.
        (list("Dr. Smith went home. Next."), ["Dr. Smith went home."], " Next."),
        (list("See e.g. the docs. End."), ["See e.g. the docs."], " End."),
        # Non-honorific look-alikes still terminate correctly.
        (["Bread. Butter."], ["Bread."], " Butter."),
        (["A! B?"], ["A!"], " B?"),
    ],
)
def test_sentence_chunker_chunks_and_flushes(
    inputs: list[str], expected_chunks: list[str], expected_flush: str
) -> None:
    chunker = SentenceChunker()

    chunks = [chunk for text in inputs if (chunk := chunker.add_text(text))]

    assert chunks == expected_chunks
    assert chunker.flush() == expected_flush
    assert chunker.flush() == ""
    assert chunker.accumulated_text == "".join(inputs)
