from __future__ import annotations

import json
import logging

import redis.asyncio as aioredis

from app.config import get_settings
from app.models import ChatMessage, MessageRole
from app.prompts.registry import registry

logger = logging.getLogger(__name__)
settings = get_settings()

HISTORY_KEY_PREFIX = "conv:"
MAX_WINDOW = 20


class ConversationManager:
    """Per-session conversation history with sliding window + summarization."""

    def __init__(self, redis: aioredis.Redis) -> None:
        self._redis = redis

    def _key(self, session_id: str) -> str:
        return f"{HISTORY_KEY_PREFIX}{session_id}"

    async def get_history(self, session_id: str) -> list[ChatMessage]:
        raw = await self._redis.get(self._key(session_id))
        if not raw:
            return []
        return [ChatMessage(**m) for m in json.loads(raw)]

    async def append(self, session_id: str, message: ChatMessage) -> None:
        history = await self.get_history(session_id)
        history.append(message)

        if len(history) > MAX_WINDOW:
            history = await self._summarize_and_trim(history)

        await self._redis.setex(
            self._key(session_id),
            settings.conversation_ttl_seconds,
            json.dumps([m.model_dump(mode="json") for m in history]),
        )

    async def _summarize_and_trim(
        self, history: list[ChatMessage]
    ) -> list[ChatMessage]:
        """Summarize oldest half of history to keep context window manageable."""
        from openai import AsyncOpenAI

        to_summarize = history[: MAX_WINDOW // 2]
        to_keep = history[MAX_WINDOW // 2 :]

        history_text = "\n".join(
            f"{m.role.value.upper()}: {m.content}" for m in to_summarize
        )
        system, user_msg = registry.format("summarize", history=history_text)

        client = AsyncOpenAI(api_key=settings.openai_api_key)
        resp = await client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=512,
        )
        summary = resp.choices[0].message.content or ""
        summary_msg = ChatMessage(
            role=MessageRole.SYSTEM,
            content=f"[Conversation summary]: {summary}",
        )
        logger.debug("Summarized %d messages into 1 summary block", len(to_summarize))
        return [summary_msg] + to_keep

    async def clear(self, session_id: str) -> None:
        await self._redis.delete(self._key(session_id))

    async def format_for_llm(self, session_id: str) -> list[dict[str, str]]:
        history = await self.get_history(session_id)
        return [{"role": m.role.value, "content": m.content} for m in history]
