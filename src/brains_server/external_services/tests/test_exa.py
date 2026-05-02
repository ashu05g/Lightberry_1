"""Tests for the Exa web search service result formatter.

These run as plain unit tests in CI — they don't hit the live API. The
snapshot below mirrors the shape returned by `AsyncExa.search` with
`type="fast"` and `contents={"highlights": {"max_characters": 4000}}`,
captured against the real API on 2026-04-28.
"""

from exa_py.api import Result, SearchResponse

from brains_server.external_services.exa import _format_results

# ---------------------------------------------------------------------------
# Snapshot — abridged real `AsyncExa.search` response for the query
# "humanoid robot demo at CES" (highlights truncated to keep the snapshot
# readable; the formatter doesn't care about highlight length).
# ---------------------------------------------------------------------------

CES_SNAPSHOT = SearchResponse(
    results=[
        Result(
            url="https://cnet.com/tech/boston-dynamics-new-atlas-robot-make-public-debut-with-jaunty-human-walk/",
            id="https://cnet.com/tech/boston-dynamics-new-atlas-robot-make-public-debut-with-jaunty-human-walk/",
            title="Boston Dynamics' New Atlas Robot Makes Public Debut With Jaunty Human Walk - CNET",
            highlights=[
                "At CES 2026, Boston Dynamics unveiled the latest version of Atlas, "
                "its general-purpose humanoid robot.",
                "Atlas will work in Hyundai's manufacturing plants.",
            ],
        ),
        Result(
            url="https://www.theverge.com/news/852741/switchbot-onero-h1-humanoid-household-robot-ces-2026",
            id="https://www.theverge.com/news/852741/switchbot-onero-h1-humanoid-household-robot-ces-2026",
            title="SwitchBot brings a humanoid home robot to CES | The Verge",
            highlights=[
                "Debuting at CES 2026, the Onero H1 uses cameras, articulated arms, and an "
                "on-device AI model to tackle household tasks.",
            ],
        ),
        Result(
            url="https://www.prnewswire.com/news-releases/engineai-robotics-technology-introduces-the-t800-humanoid-robot-at-ces-2026-302655094.html",
            id="https://www.prnewswire.com/news-releases/engineai-robotics-technology-introduces-the-t800-humanoid-robot-at-ces-2026-302655094.html",
            title="ENGINEAI Robotics Technology Introduces the T800 Humanoid Robot at CES 2026",
            highlights=[],
        ),
    ],
    resolved_search_type="fast",
    auto_date=None,
)


def test_format_results_includes_header_titles_and_urls() -> None:
    output = _format_results("humanoid robot demo at CES", CES_SNAPSHOT)
    assert 'Web search results for "humanoid robot demo at CES":' in output
    assert "[1] Boston Dynamics' New Atlas Robot" in output
    assert "https://cnet.com/tech/boston-dynamics-new-atlas-robot" in output
    assert "[2] SwitchBot brings a humanoid home robot to CES | The Verge" in output
    assert "[3] ENGINEAI Robotics Technology Introduces the T800 Humanoid Robot at CES 2026" in output


def test_format_results_includes_highlights() -> None:
    output = _format_results("humanoid robot demo at CES", CES_SNAPSHOT)
    assert "At CES 2026, Boston Dynamics unveiled the latest version of Atlas" in output
    assert "Atlas will work in Hyundai's manufacturing plants." in output
    assert "Debuting at CES 2026, the Onero H1" in output


def test_format_results_renders_result_with_no_highlights() -> None:
    output = _format_results("q", CES_SNAPSHOT)
    # Third result has no highlights — header + URL still present.
    assert "[3] ENGINEAI Robotics Technology Introduces the T800 Humanoid Robot at CES 2026" in output
    assert "prnewswire.com" in output


def test_format_results_no_results_message() -> None:
    empty = SearchResponse(results=[], resolved_search_type="fast", auto_date=None)
    assert _format_results("nothing", empty) == 'No web results found for "nothing".'


def test_format_results_handles_missing_title() -> None:
    response = SearchResponse(
        results=[Result(url="https://example.com/x", id="https://example.com/x", title=None, highlights=[])],
        resolved_search_type="fast",
        auto_date=None,
    )
    output = _format_results("q", response)
    assert "(untitled)" in output
    assert "https://example.com/x" in output


def test_format_results_skips_blank_highlights() -> None:
    response = SearchResponse(
        results=[
            Result(
                url="https://example.com/y",
                id="https://example.com/y",
                title="Example",
                highlights=["", "  ", "real highlight"],
            ),
        ],
        resolved_search_type="fast",
        auto_date=None,
    )
    output = _format_results("q", response)
    assert "real highlight" in output
    # Only one bullet line for highlights — the blank/whitespace ones are dropped.
    assert output.count("    - ") == 1
