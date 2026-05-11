from __future__ import annotations

import logging
import re

from app.config import get_settings
from app.models import Document

logger = logging.getLogger(__name__)
settings = get_settings()

# Basic PII patterns
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email", re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("credit_card", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("phone", re.compile(r"\b(\+1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")),
]

_TOXIC_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(kill|murder|bomb|attack)\b", re.IGNORECASE),
]


class ContentFilter:
    """Filters retrieved documents before they reach the LLM."""

    def filter_document(self, doc: Document) -> Document:
        content = doc.content
        if settings.enable_pii_filter:
            content = self._redact_pii(content)
        return doc.model_copy(update={"content": content})

    def filter_documents(self, docs: list[Document]) -> list[Document]:
        filtered = [self.filter_document(d) for d in docs]
        before = len(docs)
        # Remove documents that are primarily toxic
        filtered = [d for d in filtered if not self._is_toxic(d.content)]
        removed = before - len(filtered)
        if removed:
            logger.warning("Removed %d toxic documents from context", removed)
        return filtered

    @staticmethod
    def _redact_pii(text: str) -> str:
        for label, pattern in _PII_PATTERNS:
            text = pattern.sub(f"[{label.upper()}_REDACTED]", text)
        return text

    @staticmethod
    def _is_toxic(text: str) -> bool:
        return any(p.search(text) for p in _TOXIC_PATTERNS)
