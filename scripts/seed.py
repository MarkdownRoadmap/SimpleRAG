from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
DATA_DIR = Path(__file__).parent.parent / "data"


async def seed(incremental: bool = True) -> None:
    """Ingest raw documents → process → embed → upsert to vector DB."""
    from openai import AsyncOpenAI
    from qdrant_client import AsyncQdrantClient, models  # type: ignore[import]
    from app.config import get_settings

    settings = get_settings()
    openai = AsyncOpenAI(api_key=settings.openai_api_key)
    qdrant = AsyncQdrantClient(url=settings.vector_db_url, api_key=settings.vector_db_api_key)

    # Ensure collection exists
    collections = await qdrant.get_collections()
    names = [c.name for c in collections.collections]
    if settings.vector_db_collection not in names:
        await qdrant.create_collection(
            collection_name=settings.vector_db_collection,
            vectors_config=models.VectorParams(size=settings.embedding_dim, distance=models.Distance.COSINE),
        )
        logger.info("Created collection: %s", settings.vector_db_collection)

    raw_files = list((DATA_DIR / "raw").glob("**/*"))
    logger.info("Seeding %d raw files (incremental=%s)", len(raw_files), incremental)

    seeded = 0
    for path in raw_files:
        if not path.is_file():
            continue
        try:
            content = path.read_text(errors="ignore")
            chunks = _chunk(content, chunk_size=512, overlap=64)
            for i, chunk in enumerate(chunks):
                doc_id = hashlib.sha256(f"{path}:{i}".encode()).hexdigest()[:16]

                # Skip if already indexed and incremental
                if incremental:
                    existing = await qdrant.retrieve(
                        collection_name=settings.vector_db_collection,
                        ids=[doc_id],
                    )
                    if existing:
                        continue

                embed_resp = await openai.embeddings.create(
                    model=settings.openai_embedding_model, input=chunk
                )
                vector = embed_resp.data[0].embedding

                await qdrant.upsert(
                    collection_name=settings.vector_db_collection,
                    points=[
                        models.PointStruct(
                            id=doc_id,
                            vector=vector,
                            payload={"content": chunk, "source": str(path), "chunk_index": i},
                        )
                    ],
                )
                seeded += 1
        except Exception as exc:
            logger.error("Failed to seed %s: %s", path, exc)

    logger.info("Seeding complete: %d chunks upserted", seeded)


def _chunk(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i: i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks


if __name__ == "__main__":
    asyncio.run(seed())
