from __future__ import annotations

import logging

from app.config import get_settings
from app.models import Document, GradeLabel, GradedDocument, RetrievalSource

logger = logging.getLogger(__name__)
settings = get_settings()

MAX_RETRIES = 2


class AdaptiveRouter:
    """Self-correcting mid-pipeline router. Falls back when retrieval quality is poor."""

    def should_fallback(self, graded: list[GradedDocument]) -> bool:
        """Return True if not enough relevant documents were found."""
        if not graded:
            return True
        relevant_count = sum(1 for g in graded if g.grade == GradeLabel.RELEVANT)
        return relevant_count < max(1, len(graded) // 3)

    async def fallback_retrieve(
        self,
        query: str,
        original_source: RetrievalSource,
        attempt: int,
    ) -> tuple[list[Document], RetrievalSource]:
        """Escalate through fallback chain."""
        from app.agents.tools.web_search import WebSearchTool
        from app.services.query_rewriter import QueryRewriter

        if attempt == 1 and original_source != RetrievalSource.WEB_SEARCH:
            # First fallback: rewrite and retry vector DB
            logger.info("Adaptive fallback #1: rewriting query for %r", query[:60])
            rewriter = QueryRewriter()
            rewritten = await rewriter.rewrite(query)
            from app.components.hybrid_retriever import HybridRetriever
            retriever = HybridRetriever()
            docs = await retriever.retrieve(rewritten)
            return docs, RetrievalSource.VECTOR_DB

        elif settings.fallback_to_web_search:
            # Second fallback: live web search
            logger.info("Adaptive fallback #2: web search for %r", query[:60])
            tool = WebSearchTool()
            docs = await tool.search(query)
            return docs, RetrievalSource.WEB_SEARCH

        logger.warning("All fallbacks exhausted for query: %r", query[:60])
        return [], original_source
