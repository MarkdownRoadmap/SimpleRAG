from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import redis.asyncio as aioredis

from app.models import ServiceHealth

logger = logging.getLogger(__name__)


async def _check_redis(redis: aioredis.Redis) -> ServiceHealth:
    t0 = time.perf_counter()
    try:
        await redis.ping()
        return ServiceHealth(name="redis", healthy=True, latency_ms=(time.perf_counter() - t0) * 1000)
    except Exception as exc:
        return ServiceHealth(name="redis", healthy=False, error=str(exc))


async def _check_vector_db() -> ServiceHealth:
    from app.config import get_settings
    import httpx

    settings = get_settings()
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{settings.vector_db_url}/healthz")
            resp.raise_for_status()
        return ServiceHealth(name="vector_db", healthy=True, latency_ms=(time.perf_counter() - t0) * 1000)
    except Exception as exc:
        return ServiceHealth(name="vector_db", healthy=False, error=str(exc))


async def _check_openai() -> ServiceHealth:
    from app.config import get_settings
    import httpx

    settings = get_settings()
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                "https://api.openai.com/v1/models",
                headers={"Authorization": f"Bearer {settings.openai_api_key}"},
            )
            resp.raise_for_status()
        return ServiceHealth(name="openai_api", healthy=True, latency_ms=(time.perf_counter() - t0) * 1000)
    except Exception as exc:
        return ServiceHealth(name="openai_api", healthy=False, error=str(exc))


async def run_checks(redis: aioredis.Redis) -> list[ServiceHealth]:
    checks = await asyncio.gather(
        _check_redis(redis),
        _check_vector_db(),
        _check_openai(),
        return_exceptions=False,
    )
    for check in checks:
        status = "✓" if check.healthy else "✗"
        logger.info("%s %s (%.1fms)", status, check.name, check.latency_ms or 0)
    return list(checks)


if __name__ == "__main__":
    async def _main() -> None:
        import json
        redis = await aioredis.from_url("redis://localhost:6379/0")
        services = await run_checks(redis)
        print(json.dumps([s.model_dump() for s in services], indent=2))
        await redis.aclose()

    asyncio.run(_main())
