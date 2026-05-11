from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)


async def migrate_vector_index(new_model: str) -> None:
    """Re-embed all documents in the vector DB using a new embedding model."""
    from openai import AsyncOpenAI
    from qdrant_client import AsyncQdrantClient, models  # type: ignore[import]
    from app.config import get_settings

    settings = get_settings()
    openai = AsyncOpenAI(api_key=settings.openai_api_key)
    qdrant = AsyncQdrantClient(url=settings.vector_db_url)

    logger.info("Starting vector index migration to model: %s", new_model)
    offset = None
    migrated = 0

    while True:
        result = await qdrant.scroll(
            collection_name=settings.vector_db_collection,
            scroll_filter=None,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points, next_offset = result

        if not points:
            break

        for point in points:
            content = point.payload.get("content", "")
            embed_resp = await openai.embeddings.create(model=new_model, input=content)
            new_vector = embed_resp.data[0].embedding

            await qdrant.upsert(
                collection_name=settings.vector_db_collection,
                points=[
                    models.PointStruct(
                        id=point.id,
                        vector=new_vector,
                        payload=point.payload,
                    )
                ],
            )
            migrated += 1

        if next_offset is None:
            break
        offset = next_offset

    logger.info("Migration complete: %d documents re-embedded with %s", migrated, new_model)


if __name__ == "__main__":
    import sys
    model = sys.argv[1] if len(sys.argv) > 1 else "text-embedding-3-large"
    asyncio.run(migrate_vector_index(model))
