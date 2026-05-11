from __future__ import annotations

import json
import logging

from app.config import get_settings
from app.models import RetrievalSource
from app.prompts.registry import registry

logger = logging.getLogger(__name__)
settings = get_settings()

# Rule-based fast-path patterns
_RULE_PATTERNS: list[tuple[list[str], RetrievalSource]] = [
    (["latest", "today", "current", "news", "recent", "now", "2024", "2025"], RetrievalSource.WEB_SEARCH),
    (["def ", "function", "import ", "class ", "```", "code", "implement"], RetrievalSource.CODE_SEARCH),
    (["hello", "hi ", "thanks", "thank you", "who are you"], RetrievalSource.LLM_DIRECT),
]


class QueryRouter:
    """Routes queries to the appropriate retrieval source."""

    def _rule_based_route(self, query: str) -> RetrievalSource | None:
        lower = query.lower()
        for keywords, source in _RULE_PATTERNS:
            if any(kw in lower for kw in keywords):
                logger.debug("Rule-based route: %s for query: %r", source, query[:60])
                return source
        return None

    async def route(self, query: str) -> tuple[RetrievalSource, float]:
        """Returns (RetrievalSource, confidence)."""
        fast = self._rule_based_route(query)
        if fast:
            return fast, 1.0

        return await self._llm_route(query)

    async def _llm_route(self, query: str) -> tuple[RetrievalSource, float]:
        from openai import AsyncOpenAI

        system, user_msg = registry.format("router", query=query)
        client = AsyncOpenAI(api_key=settings.openai_api_key)
        resp = await client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_msg},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=128,
        )
        content = resp.choices[0].message.content or "{}"
        try:
            parsed = json.loads(content)
            route_str = parsed.get("route", "vector_db")
            confidence = float(parsed.get("confidence", 0.8))
            source = RetrievalSource(route_str)
            logger.debug(
                "LLM route: %s (confidence=%.2f) for query: %r",
                source,
                confidence,
                query[:60],
            )
            return source, confidence
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("Router parse error (%s); defaulting to vector_db", exc)
            return RetrievalSource.VECTOR_DB, 0.5
