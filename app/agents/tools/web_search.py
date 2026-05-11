from __future__ import annotations

import logging

from app.config import get_settings
from app.models import Document, RetrievalSource

logger = logging.getLogger(__name__)
settings = get_settings()


class WebSearchTool:
    """Live web search via Tavily API."""

    async def search(self, query: str, max_results: int | None = None) -> list[Document]:
        k = max_results or settings.web_search_max_results
        if not settings.tavily_api_key:
            logger.warning("TAVILY_API_KEY not set; skipping web search")
            return []

        try:
            from tavily import AsyncTavilyClient  # type: ignore[import]

            client = AsyncTavilyClient(api_key=settings.tavily_api_key)
            response = await client.search(query=query, max_results=k)
            docs = [
                Document(
                    id=r.get("url", f"web-{i}"),
                    content=r.get("content", ""),
                    metadata={
                        "url": r.get("url"),
                        "title": r.get("title"),
                        "score": r.get("score"),
                    },
                    score=r.get("score"),
                    source=RetrievalSource.WEB_SEARCH,
                )
                for i, r in enumerate(response.get("results", []))
            ]
            logger.debug("Web search returned %d results for: %r", len(docs), query[:60])
            return docs
        except Exception as exc:
            logger.error("Web search failed: %s", exc)
            return []
