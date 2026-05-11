from __future__ import annotations

import asyncio
import json
import logging

from app.config import get_settings
from app.prompts.registry import registry

logger = logging.getLogger(__name__)
settings = get_settings()


class QueryDecomposer:
    """Breaks complex queries into atomic sub-queries for independent resolution."""

    async def decompose(self, query: str) -> list[str]:
        """Returns a list of atomic sub-queries."""
        from openai import AsyncOpenAI

        system, user_msg = registry.format("query_decomposer", query=query)
        client = AsyncOpenAI(api_key=settings.openai_api_key)
        resp = await client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_msg},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=256,
        )
        content = resp.choices[0].message.content or "{}"
        try:
            parsed = json.loads(content)
            sub_queries: list[str] = parsed.get("sub_queries", [query])
            # Enforce depth limit
            sub_queries = sub_queries[: settings.max_query_decomposition_depth]
            logger.debug("Decomposed into %d sub-queries: %s", len(sub_queries), sub_queries)
            return sub_queries
        except (json.JSONDecodeError, KeyError):
            logger.warning("Decomposition parse failed; using original query")
            return [query]

    def needs_decomposition(self, query: str) -> bool:
        """Heuristic: long queries with conjunctions likely benefit from decomposition."""
        triggers = [" and ", " as well as ", " also ", "?", " furthermore ", " additionally "]
        lower = query.lower()
        return len(query) > 100 or sum(t in lower for t in triggers) >= 2
