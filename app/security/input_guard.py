from __future__ import annotations

import logging
import re

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# Prompt injection / jailbreak patterns (non-exhaustive, production should use a classifier)
_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore (previous|prior|above|all) instructions", re.IGNORECASE),
    re.compile(r"disregard (your|the) (system|previous) (prompt|instructions)", re.IGNORECASE),
    re.compile(r"you are now (DAN|an? unrestricted)", re.IGNORECASE),
    re.compile(r"<\|.*?\|>"),           # token injection
    re.compile(r"\[INST\]|\[/INST\]"),  # Llama template injection
    re.compile(r"system:\s*you (must|will|shall)", re.IGNORECASE),
    re.compile(r"### (instruction|system)", re.IGNORECASE),
]


class InputGuard:
    """Validates and sanitizes incoming user queries."""

    async def validate(self, query: str) -> str:
        """Raises ValueError on policy violation; returns sanitized query."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty")

        # Token limit check (rough approximation: 1 token ≈ 4 chars)
        approx_tokens = len(query) // 4
        if approx_tokens > settings.max_input_tokens:
            raise ValueError(
                f"Query too long (~{approx_tokens} tokens; max {settings.max_input_tokens})"
            )

        if settings.enable_jailbreak_detection:
            for pattern in _INJECTION_PATTERNS:
                if pattern.search(query):
                    logger.warning("Blocked injection pattern in query: %r", query[:100])
                    raise ValueError("Query contains disallowed content")

        # Sanitize: strip null bytes and excessive whitespace
        sanitized = query.replace("\x00", "").strip()
        sanitized = re.sub(r"\s{3,}", "  ", sanitized)

        return sanitized
