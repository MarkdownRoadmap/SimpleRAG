from __future__ import annotations

import logging
from typing import Any

from app.config import get_settings
from app.models import Document

logger = logging.getLogger(__name__)
settings = get_settings()


class Reranker:
    """Cross-encoder reranker. Uses Cohere Rerank API or a local cross-encoder model."""

    def __init__(self, score_threshold: float | None = None) -> None:
        self.score_threshold = score_threshold or settings.relevance_score_threshold
        self._local_model: Any | None = None

    async def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int | None = None,
    ) -> list[Document]:
        k = top_k or settings.rerank_top_k
        if not documents:
            return []

        if settings.use_cohere_reranker and settings.cohere_api_key:
            return await self._cohere_rerank(query, documents, k)
        return self._local_rerank(query, documents, k)

    async def _cohere_rerank(
        self, query: str, documents: list[Document], top_k: int
    ) -> list[Document]:
        import cohere  # type: ignore[import]

        co = cohere.AsyncClient(api_key=settings.cohere_api_key)
        results = await co.rerank(
            query=query,
            documents=[d.content for d in documents],
            top_n=top_k,
            model="rerank-english-v3.0",
        )
        reranked: list[Document] = []
        for r in results.results:
            doc = documents[r.index].model_copy(update={"score": r.relevance_score})
            if doc.score is not None and doc.score >= self.score_threshold:
                reranked.append(doc)
        logger.debug("Cohere reranker: %d → %d documents", len(documents), len(reranked))
        return reranked

    def _local_rerank(
        self, query: str, documents: list[Document], top_k: int
    ) -> list[Document]:
        try:
            from sentence_transformers import CrossEncoder  # type: ignore[import]

            if self._local_model is None:
                self._local_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

            pairs = [[query, doc.content] for doc in documents]
            scores: list[float] = self._local_model.predict(pairs).tolist()

            scored = [
                documents[i].model_copy(update={"score": float(scores[i])})
                for i in range(len(documents))
            ]
            filtered = [d for d in scored if (d.score or 0) >= self.score_threshold]
            reranked = sorted(filtered, key=lambda d: d.score or 0, reverse=True)[:top_k]
            logger.debug("Local reranker: %d → %d documents", len(documents), len(reranked))
            return reranked

        except ImportError:
            logger.warning("sentence_transformers not available; skipping reranking")
            return documents[:top_k]
