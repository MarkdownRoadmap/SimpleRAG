from __future__ import annotations

import logging
import re

from app.config import get_settings
from app.models import QueryResponse
from app.security.content_filter import ContentFilter

logger = logging.getLogger(__name__)
settings = get_settings()

HALLUCINATION_SIGNALS = [
    "as an ai language model",
    "i don't have access to real-time",
    "i cannot browse the internet",
    "my training data",
]

SAFE_FALLBACK = (
    "I'm sorry, I wasn't able to generate a safe response for your query. "
    "Please rephrase or contact support."
)


class OutputFilter:
    """Post-generation filter for the LLM response."""

    def __init__(self) -> None:
        self._content_filter = ContentFilter()

    async def filter(self, response: QueryResponse) -> QueryResponse:
        answer = response.answer

        # PII redaction in output
        if settings.enable_pii_filter:
            answer = self._content_filter._redact_pii(answer)

        # Hallucination signal detection
        lower = answer.lower()
        if any(sig in lower for sig in HALLUCINATION_SIGNALS):
            logger.warning(
                "Potential hallucination signal detected in response for query_id=%s",
                response.query_id,
            )

        # Policy: block if answer is a refusal pattern we don't want leaking
        if self._is_policy_violation(answer):
            logger.error("Policy violation in output for query_id=%s", response.query_id)
            answer = SAFE_FALLBACK

        return response.model_copy(update={"answer": answer})

    @staticmethod
    def _is_policy_violation(text: str) -> bool:
        """Placeholder for a real classifier or moderation API call."""
        return False  # Wire up OpenAI moderation endpoint in production
