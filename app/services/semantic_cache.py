from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import redis.asyncio as aioredis

from app.config import get_settings
from app.models import QueryResponse

logger = logging.getLogger(__name__)
settings = get_settings()

CACHE_KEY_PREFIX = "sem_cache:"
EMBEDDING_KEY_PREFIX = "sem_embed:"


class SemanticCache:
    """Embedding-based semantic cache backed by Redis."""

    def __init__(self, redis: aioredis.Redis) -> None:
        self._redis = redis

    async def _embed(self, text: str) -> list[float]:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=settings.openai_api_key)
        resp = await client.embeddings.create(
            model=settings.openai_embedding_model, input=text
        )
        return resp.data[0].embedding

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        va, vb = np.array(a), np.array(b)
        denom = np.linalg.norm(va) * np.linalg.norm(vb)
        return float(np.dot(va, vb) / denom) if denom > 0 else 0.0

    async def get(self, query: str) -> QueryResponse | None:
        """Return cached response if a semantically similar query exists."""
        query_embedding = await self._embed(query)
        keys = await self._redis.keys(f"{EMBEDDING_KEY_PREFIX}*")

        best_score = 0.0
        best_key: str | None = None

        for key in keys:
            raw = await self._redis.get(key)
            if raw is None:
                continue
            cached_embedding: list[float] = json.loads(raw)
            score = self._cosine_similarity(query_embedding, cached_embedding)
            if score > best_score:
                best_score = score
                best_key = key

        if best_key and best_score >= settings.semantic_cache_threshold:
            cache_id = best_key.replace(EMBEDDING_KEY_PREFIX, "")
            raw_response = await self._redis.get(f"{CACHE_KEY_PREFIX}{cache_id}")
            if raw_response:
                logger.debug("Cache HIT (score=%.3f) for query: %r", best_score, query[:60])
                response = QueryResponse(**json.loads(raw_response))
                return response.model_copy(update={"cached": True})

        logger.debug("Cache MISS (best_score=%.3f) for query: %r", best_score, query[:60])
        return None

    async def set(self, query: str, response: QueryResponse) -> None:
        """Store query embedding and response in Redis."""
        cache_id = response.query_id
        embedding = await self._embed(query)

        pipe = self._redis.pipeline()
        pipe.setex(
            f"{EMBEDDING_KEY_PREFIX}{cache_id}",
            settings.cache_ttl_seconds,
            json.dumps(embedding),
        )
        pipe.setex(
            f"{CACHE_KEY_PREFIX}{cache_id}",
            settings.cache_ttl_seconds,
            response.model_dump_json(),
        )
        await pipe.execute()
        logger.debug("Cached response for query_id=%s", cache_id)

    async def invalidate(self, query_id: str) -> None:
        await self._redis.delete(
            f"{CACHE_KEY_PREFIX}{query_id}",
            f"{EMBEDDING_KEY_PREFIX}{query_id}",
        )
