from __future__ import annotations

import json
import logging

import redis.asyncio as aioredis

from app.models import FeedbackRecord, FeedbackRequest

logger = logging.getLogger(__name__)

FEEDBACK_KEY_PREFIX = "feedback:"


class FeedbackStore:
    def __init__(self, redis: aioredis.Redis) -> None:
        self._redis = redis

    async def save(self, request: FeedbackRequest) -> str:
        record = FeedbackRecord(**request.model_dump())
        await self._redis.lpush(
            f"{FEEDBACK_KEY_PREFIX}{request.session_id}",
            record.model_dump_json(),
        )
        # Global feedback list for offline analysis
        await self._redis.lpush("feedback:all", record.model_dump_json())
        logger.info("Feedback recorded: %s type=%s", record.id, record.feedback_type)
        return record.id

    async def get_session_feedback(self, session_id: str) -> list[FeedbackRecord]:
        raw_list = await self._redis.lrange(f"{FEEDBACK_KEY_PREFIX}{session_id}", 0, -1)
        return [FeedbackRecord(**json.loads(r)) for r in raw_list]

    async def get_all(self, limit: int = 100) -> list[FeedbackRecord]:
        raw_list = await self._redis.lrange("feedback:all", 0, limit - 1)
        return [FeedbackRecord(**json.loads(r)) for r in raw_list]
