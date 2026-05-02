"""Exa web search service."""

from typing import Final

from exa_py import AsyncExa
from exa_py.api import SearchResponse
from pydantic import BaseModel

from brains_server.platforms.gcp import GcpSecretAccessor

#: Default search type. "fast" trades synthesis depth for ~450 ms latency.
DEFAULT_SEARCH_TYPE: Final = "fast"
#: Default number of results to return per search.
DEFAULT_NUM_RESULTS: Final = 5
#: Default per-result highlight character budget.
DEFAULT_HIGHLIGHT_MAX_CHARACTERS: Final = 4000
#: Maximum number of results the tool is allowed to request.
MAX_NUM_RESULTS: Final = 10


class ExaConfig(BaseModel):
    """Configuration for the Exa web search service."""

    #: API key for Exa.
    api_key: str
    #: Search type to use.
    search_type: str = DEFAULT_SEARCH_TYPE
    #: Number of results to return.
    num_results: int = DEFAULT_NUM_RESULTS
    #: Maximum characters per highlight passage.
    highlight_max_characters: int = DEFAULT_HIGHLIGHT_MAX_CHARACTERS

    @classmethod
    async def create(cls, api_key: str | None = None) -> ExaConfig:
        """Build an `ExaConfig`, sourcing the API key from GCP Secret Manager."""
        return cls(api_key=api_key or await GcpSecretAccessor.get_secret("exa-api-key", "EXA_API_KEY"))


class ExaWebSearchService:
    """Web search via the Exa API."""

    def __init__(self, config: ExaConfig) -> None:
        self._config = config
        self._client = AsyncExa(api_key=config.api_key)

    async def search(self, query: str, num_results: int | None = None) -> str:
        """Search the web for `query` and return a formatted, LLM-friendly digest.

        Args:
            query: The search query.
            num_results: Number of results to return. Capped at `MAX_NUM_RESULTS`.

        Returns:
            A formatted string of the top results with title, URL, and highlights.
        """
        clamped_num_results = max(1, min(num_results or self._config.num_results, MAX_NUM_RESULTS))
        results = await self._client.search(
            query,
            type=self._config.search_type,
            num_results=clamped_num_results,
            contents={"highlights": {"max_characters": self._config.highlight_max_characters}},
        )
        return _format_results(query, results)


def _format_results(query: str, results: SearchResponse) -> str:
    """Format Exa results into a compact, LLM-friendly string."""
    if not results.results:
        return f'No web results found for "{query}".'

    lines = [f'Web search results for "{query}":']
    for index, result in enumerate(results.results, start=1):
        title = (result.title or "").strip() or "(untitled)"
        lines.append(f"\n[{index}] {title}\n    {result.url}")
        for highlight in result.highlights or []:
            text = (highlight or "").strip()
            if text:
                lines.append(f"    - {text}")
    return "\n".join(lines)
