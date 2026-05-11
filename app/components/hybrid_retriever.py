from __future__ import annotations

import logging
import math
from typing import Any

from app.config import get_settings
from app.models import Document, RetrievalSource

logger = logging.getLogger(__name__)
settings = get_settings()


def _reciprocal_rank_fusion(
    dense_results: list[Document],
    sparse_results: list[Document],
    k: int = 60,
    alpha: float = 0.5,
) -> list[Document]:
    """Merge dense + sparse rankings via Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    docs: dict[str, Document] = {}

    for rank, doc in enumerate(dense_results):
        scores[doc.id] = scores.get(doc.id, 0.0) + alpha * (1.0 / (k + rank + 1))
        docs[doc.id] = doc

    for rank, doc in enumerate(sparse_results):
        scores[doc.id] = scores.get(doc.id, 0.0) + (1 - alpha) * (1.0 / (k + rank + 1))
        docs[doc.id] = doc

    merged = sorted(docs.values(), key=lambda d: scores[d.id], reverse=True)
    for doc in merged:
        doc.score = scores[doc.id]
    return merged


class HybridRetriever:
    """Combines dense vector search with sparse BM25 retrieval using RRF."""

    def __init__(
        self,
        top_k: int | None = None,
        alpha: float | None = None,
    ) -> None:
        self.top_k = top_k or settings.retrieval_top_k
        self.alpha = alpha if alpha is not None else settings.hybrid_alpha
        self._vector_client: Any | None = None
        self._bm25_index: Any | None = None

    async def _get_vector_client(self) -> Any:
        if self._vector_client is None:
            from qdrant_client import AsyncQdrantClient  # type: ignore[import]
            self._vector_client = AsyncQdrantClient(
                url=settings.vector_db_url,
                api_key=settings.vector_db_api_key,
            )
        return self._vector_client

    async def _dense_search(self, query: str, top_k: int) -> list[Document]:
        from openai import AsyncOpenAI  # type: ignore[import]
        openai_client = AsyncOpenAI(api_key=settings.openai_api_key)
        embed_response = await openai_client.embeddings.create(
            model=settings.openai_embedding_model,
            input=query,
        )
        vector = embed_response.data[0].embedding

        client = await self._get_vector_client()
        results = await client.search(
            collection_name=settings.vector_db_collection,
            query_vector=vector,
            limit=top_k,
            with_payload=True,
        )
        return [
            Document(
                id=str(r.id),
                content=r.payload.get("content", ""),
                metadata=r.payload,
                score=r.score,
                source=RetrievalSource.VECTOR_DB,
            )
            for r in results
        ]

    def _sparse_search(self, query: str, top_k: int) -> list[Document]:
        """BM25 over in-memory index. In production, use Elasticsearch or OpenSearch."""
        if self._bm25_index is None:
            logger.warning("BM25 index not loaded; skipping sparse retrieval")
            return []
        try:
            from rank_bm25 import BM25Okapi  # type: ignore[import]
            tokenized = query.lower().split()
            scores = self._bm25_index.get_scores(tokenized)
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
            return [
                Document(
                    id=f"bm25-{i}",
                    content=self._bm25_corpus[i],
                    score=float(scores[i]),
                    source=RetrievalSource.VECTOR_DB,
                )
                for i in top_indices
                if scores[i] > 0
            ]
        except ImportError:
            logger.error("rank_bm25 not installed; skipping sparse retrieval")
            return []

    async def retrieve(self, query: str, top_k: int | None = None) -> list[Document]:
        k = top_k or self.top_k
        logger.debug("HybridRetriever: query=%r top_k=%d alpha=%.2f", query, k, self.alpha)

        dense = await self._dense_search(query, k * 2)
        sparse = self._sparse_search(query, k * 2)

        if not sparse:
            logger.debug("Falling back to dense-only retrieval")
            return dense[:k]

        merged = _reciprocal_rank_fusion(dense, sparse, alpha=self.alpha)
        return merged[:k]

    def load_bm25_corpus(self, documents: list[str]) -> None:
        """Load a corpus for BM25. Call during app startup after seeding."""
        try:
            from rank_bm25 import BM25Okapi  # type: ignore[import]
            tokenized = [doc.lower().split() for doc in documents]
            self._bm25_index = BM25Okapi(tokenized)
            self._bm25_corpus = documents
            logger.info("BM25 index loaded with %d documents", len(documents))
        except ImportError:
            logger.error("rank_bm25 not installed; BM25 disabled")
