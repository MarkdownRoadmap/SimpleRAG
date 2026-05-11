from __future__ import annotations

from app.components.hybrid_retriever import HybridRetriever
from app.models import Document


class VectorSearchTool:
    """Tool wrapper for vector DB retrieval via HybridRetriever."""

    def __init__(self) -> None:
        self._retriever = HybridRetriever()

    async def search(self, query: str, top_k: int | None = None) -> list[Document]:
        return await self._retriever.retrieve(query, top_k=top_k)
