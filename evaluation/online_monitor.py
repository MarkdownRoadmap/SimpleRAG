from __future__ import annotations

import asyncio
import json
import logging
import random
from datetime import datetime

import redis.asyncio as aioredis

logger = logging.getLogger(__name__)

SAMPLE_RATE = 0.1  # Sample 10% of live traffic


class OnlineMonitor:
    """Real-time quality monitoring. Samples live traffic and scores asynchronously."""

    def __init__(self, redis: aioredis.Redis) -> None:
        self._redis = redis
        self._running = False

    async def maybe_score(self, query: str, answer: str, query_id: str) -> None:
        """Probabilistically sample and score this response."""
        if random.random() > SAMPLE_RATE:
            return
        asyncio.create_task(self._score_and_log(query, answer, query_id))

    async def _score_and_log(self, query: str, answer: str, query_id: str) -> None:
        from openai import AsyncOpenAI
        from app.config import get_settings

        settings = get_settings()
        client = AsyncOpenAI(api_key=settings.openai_api_key)

        try:
            prompt = (
                f"Rate the quality of this answer for the given query.\n"
                f"Query: {query}\nAnswer: {answer}\n\n"
                "Respond with JSON: {\"quality\": 0.0-1.0, \"issues\": [\"...\"]}"
            )
            resp = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                max_tokens=128,
                temperature=0.0,
            )
            scored = json.loads(resp.choices[0].message.content or "{}")
            record = {
                "query_id": query_id,
                "quality": scored.get("quality", 0.5),
                "issues": scored.get("issues", []),
                "timestamp": datetime.utcnow().isoformat(),
            }
            await self._redis.lpush("monitor:quality_log", json.dumps(record))
            await self._redis.ltrim("monitor:quality_log", 0, 4999)

            quality = record["quality"]
            if quality < 0.5:
                logger.warning("Low quality response detected: query_id=%s quality=%.2f", query_id, quality)

        except Exception as exc:
            logger.error("Online monitor scoring failed: %s", exc)

    async def get_recent_metrics(self, limit: int = 50) -> dict:
        raw = await self._redis.lrange("monitor:quality_log", 0, limit - 1)
        records = [json.loads(r) for r in raw]
        if not records:
            return {"avg_quality": None, "total_sampled": 0}
        scores = [r["quality"] for r in records if "quality" in r]
        return {
            "avg_quality": round(sum(scores) / len(scores), 4) if scores else None,
            "total_sampled": len(records),
            "recent": records[:10],
        }
