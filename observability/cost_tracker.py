from __future__ import annotations

import json
import logging
from datetime import datetime

import redis.asyncio as aioredis

from app.config import get_settings
from app.models import TokenUsage

logger = logging.getLogger(__name__)
settings = get_settings()


class CostTracker:
    def __init__(self, redis: aioredis.Redis) -> None:
        self._redis = redis

    async def record(self, user_id: str, query_id: str, usage: TokenUsage) -> None:
        today = datetime.utcnow().strftime("%Y-%m-%d")
        month = datetime.utcnow().strftime("%Y-%m")

        record = {
            "query_id": query_id,
            "user_id": user_id,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
            "cost_usd": usage.estimated_cost_usd,
            "timestamp": datetime.utcnow().isoformat(),
        }

        pipe = self._redis.pipeline()
        # Per-user daily spend
        pipe.incrbyfloat(f"cost:user:{user_id}:{today}", usage.estimated_cost_usd)
        # Global daily spend
        pipe.incrbyfloat(f"cost:global:{today}", usage.estimated_cost_usd)
        # Monthly aggregate
        pipe.incrbyfloat(f"cost:global:{month}", usage.estimated_cost_usd)
        # Raw log
        pipe.lpush("cost:log", json.dumps(record))
        pipe.ltrim("cost:log", 0, 9999)
        await pipe.execute()

        await self._check_alert(today)

    async def _check_alert(self, day: str) -> None:
        raw = await self._redis.get(f"cost:global:{day}")
        daily_total = float(raw or 0)
        if daily_total >= settings.cost_alert_threshold_usd:
            logger.warning(
                "COST ALERT: Daily spend $%.4f exceeds threshold $%.2f",
                daily_total,
                settings.cost_alert_threshold_usd,
            )

    async def get_daily_spend(self, day: str | None = None) -> float:
        d = day or datetime.utcnow().strftime("%Y-%m-%d")
        raw = await self._redis.get(f"cost:global:{d}")
        return float(raw or 0)

    async def get_user_spend(self, user_id: str, day: str | None = None) -> float:
        d = day or datetime.utcnow().strftime("%Y-%m-%d")
        raw = await self._redis.get(f"cost:user:{user_id}:{d}")
        return float(raw or 0)
