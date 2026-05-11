from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.components.hybrid_retriever import HybridRetriever, _reciprocal_rank_fusion
from app.components.reranker import Reranker
from app.models import Document, RetrievalSource


def _make_doc(id: str, content: str, score: float = 0.8) -> Document:
    return Document(id=id, content=content, score=score, source=RetrievalSource.VECTOR_DB)


# ── RRF ──────────────────────────────────────────────────────────────────────

def test_rrf_merges_results():
    dense = [_make_doc("a", "doc a"), _make_doc("b", "doc b")]
    sparse = [_make_doc("b", "doc b"), _make_doc("c", "doc c")]
    merged = _reciprocal_rank_fusion(dense, sparse)
    ids = [d.id for d in merged]
    assert "b" in ids  # shared doc should rank high
    assert len(merged) == 3


def test_rrf_alpha_zero_prefers_sparse():
    dense = [_make_doc("a", "dense top")]
    sparse = [_make_doc("b", "sparse top"), _make_doc("a", "dense top")]
    merged = _reciprocal_rank_fusion(dense, sparse, alpha=0.0)
    assert merged[0].id == "b"


def test_rrf_alpha_one_prefers_dense():
    dense = [_make_doc("a", "dense top")]
    sparse = [_make_doc("b", "sparse top"), _make_doc("a", "dense top")]
    merged = _reciprocal_rank_fusion(dense, sparse, alpha=1.0)
    assert merged[0].id == "a"


# ── HybridRetriever ───────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_hybrid_retriever_dense_only_when_no_bm25():
    retriever = HybridRetriever(top_k=3)
    mock_docs = [_make_doc(f"d{i}", f"content {i}") for i in range(5)]

    with patch.object(retriever, "_dense_search", AsyncMock(return_value=mock_docs)):
        results = await retriever.retrieve("test query")

    assert len(results) == 3
    assert all(isinstance(d, Document) for d in results)


@pytest.mark.asyncio
async def test_hybrid_retriever_merges_when_bm25_available():
    retriever = HybridRetriever(top_k=5)
    dense_docs = [_make_doc(f"d{i}", f"dense {i}") for i in range(4)]
    sparse_docs = [_make_doc(f"s{i}", f"sparse {i}") for i in range(4)]

    retriever._bm25_index = MagicMock()
    with (
        patch.object(retriever, "_dense_search", AsyncMock(return_value=dense_docs)),
        patch.object(retriever, "_sparse_search", MagicMock(return_value=sparse_docs)),
    ):
        results = await retriever.retrieve("test query")

    assert len(results) <= 5


# ── Reranker ──────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_reranker_returns_empty_for_no_docs():
    reranker = Reranker()
    result = await reranker.rerank("query", [])
    assert result == []


@pytest.mark.asyncio
async def test_reranker_filters_by_threshold():
    reranker = Reranker(score_threshold=0.9)
    docs = [
        _make_doc("high", "very relevant content", score=0.95),
        _make_doc("low", "unrelated content", score=0.2),
    ]

    mock_scores = [0.95, 0.2]

    with patch.object(reranker, "_local_rerank", return_value=[docs[0]]):
        result = await reranker.rerank("query", docs, top_k=5)

    assert len(result) == 1
    assert result[0].id == "high"
