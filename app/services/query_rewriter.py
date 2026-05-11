from __future__ import annotations

import logging

from app.config import get_settings
from app.prompts.registry import registry

logger = logging.getLogger(__name__)
settings = get_settings()


class QueryRewriter:
    """Rewrites user queries for better retrieval via LLM or HyDE."""

    async def rewrite(self, query: str) -> str:
        """Standard LLM-based query rewrite for clarity and specificity."""
        from openai import AsyncOpenAI

        system, user_msg = registry.format("query_rewrite", query=query)
        client = AsyncOpenAI(api_key=settings.openai_api_key)
        resp = await client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=256,
        )
        rewritten = (resp.choices[0].message.content or query).strip()
        logger.debug("Rewritten: %r → %r", query[:60], rewritten[:60])
        return rewritten

    async def hyde(self, query: str) -> str:
        """Hypothetical Document Embedding: generate a hypothetical answer for embedding."""
        from openai import AsyncOpenAI

        system, user_msg = registry.format("hyde", query=query)
        client = AsyncOpenAI(api_key=settings.openai_api_key)
        resp = await client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
            max_tokens=512,
        )
        hypothetical_doc = (resp.choices[0].message.content or query).strip()
        logger.debug("HyDE generated %d chars for query: %r", len(hypothetical_doc), query[:60])
        return hypothetical_doc
