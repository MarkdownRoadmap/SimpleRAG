from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.models import Document, QueryResponse, RetrievalSource
from app.services.semantic_cache import SemanticCache


def _mock_redis() -> MagicMock:
    r = MagicMock()
    r.keys = AsyncMock(return_value=[])
    r.get = AsyncMock(return_value=None)
    r.pipeline = MagicMock(return_value=MagicMock(
        setex=MagicMock(), execute=AsyncMock(return_value=[True, True])
    ))
    return r


def _make_response(query_id: str = "q123") -> QueryResponse:
    return QueryResponse(
        query_id=query_id,
        original_query="what is RAG?",
        answer="RAG is retrieval augmented generation.",
        sources=[Document(id="d1", content="context", source=RetrievalSource.VECTOR_DB)],
        retrieval_source=RetrievalSource.VECTOR_DB,
        session_id="sess1",
        latency_ms=120.0,
    )


@pytest.mark.asyncio
async def test_cache_miss_returns_none():
    redis = _mock_redis()
    cache = SemanticCache(redis)

    embedding = [0.1] * 1536
    with patch.object(cache, "_embed", AsyncMock(return_value=embedding)):
        result = await cache.get("what is RAG?")

    assert result is None


@pytest.mark.asyncio
async def test_cache_hit_returns_response():
    redis = _mock_redis()
    response = _make_response()

    # Simulate a stored embedding key
    redis.keys = AsyncMock(return_value=["sem_embed:q123"])
    stored_embedding = [0.99] * 1536
    current_embedding = [0.99] * 1536  # identical → cosine sim = 1.0

    redis.get = AsyncMock(side_effect=lambda key: (
        json.dumps(stored_embedding) if "sem_embed" in key
        else response.model_dump_json()
    ))

    cache = SemanticCache(redis)
    with patch.object(cache, "_embed", AsyncMock(return_value=current_embedding)):
        result = await cache.get("what is RAG?")

    assert result is not None
    assert result.cached is True
    assert result.query_id == "q123"


@pytest.mark.asyncio
async def test_cache_below_threshold_returns_none():
    redis = _mock_redis()
    response = _make_response()

    redis.keys = AsyncMock(return_value=["sem_embed:q123"])
    stored_embedding = [1.0] + [0.0] * 1535
    query_embedding = [0.0] * 1535 + [1.0]  # orthogonal → cosine sim = 0.0

    redis.get = AsyncMock(return_value=json.dumps(stored_embedding))

    cache = SemanticCache(redis)
    with patch.object(cache, "_embed", AsyncMock(return_value=query_embedding)):
        result = await cache.get("completely different query")

    assert result is None


@pytest.mark.asyncio
async def test_cache_set_calls_redis_pipeline():
    redis = _mock_redis()
    pipe = MagicMock()
    pipe.setex = MagicMock()
    pipe.execute = AsyncMock(return_value=[True, True])
    redis.pipeline = MagicMock(return_value=pipe)

    cache = SemanticCache(redis)
    response = _make_response()
    embedding = [0.5] * 1536

    with patch.object(cache, "_embed", AsyncMock(return_value=embedding)):
        await cache.set("what is RAG?", response)

    assert pipe.setex.call_count == 2  # one for embedding, one for response
    pipe.execute.assert_awaited_once()
