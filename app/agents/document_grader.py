from __future__ import annotations

import asyncio
import json
import logging

from app.config import get_settings
from app.models import Document, GradeLabel, GradedDocument
from app.prompts.registry import registry

logger = logging.getLogger(__name__)
settings = get_settings()


class DocumentGrader:
    """LLM-based relevance grader for retrieved documents."""

    async def grade_one(self, query: str, document: Document) -> GradedDocument:
        from openai import AsyncOpenAI

        system, user_msg = registry.format(
            "document_grader", query=query, document=document.content[:2000]
        )
        client = AsyncOpenAI(api_key=settings.openai_api_key)
        resp = await client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_msg},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=64,
        )
        content = resp.choices[0].message.content or "{}"
        try:
            parsed = json.loads(content)
            grade = GradeLabel(parsed.get("grade", "not_relevant"))
            confidence = float(parsed.get("confidence", 0.5))
        except (json.JSONDecodeError, ValueError):
            grade = GradeLabel.NOT_RELEVANT
            confidence = 0.0

        return GradedDocument(document=document, grade=grade, confidence=confidence)

    async def grade_all(
        self, query: str, documents: list[Document]
    ) -> list[GradedDocument]:
        """Grade all documents concurrently."""
        graded = await asyncio.gather(
            *[self.grade_one(query, doc) for doc in documents],
            return_exceptions=False,
        )
        relevant = [g for g in graded if g.grade == GradeLabel.RELEVANT]
        logger.debug(
            "Graded %d documents: %d relevant", len(documents), len(relevant)
        )
        return list(graded)

    def filter_relevant(self, graded: list[GradedDocument]) -> list[Document]:
        return [g.document for g in graded if g.grade == GradeLabel.RELEVANT]
