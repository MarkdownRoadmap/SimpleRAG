from __future__ import annotations

import logging

from app.config import get_settings
from app.models import Document, RetrievalSource

logger = logging.getLogger(__name__)
settings = get_settings()


class CodeSearchTool:
    """Code search via GitHub API or local code index."""

    async def search(self, query: str, max_results: int = 5) -> list[Document]:
        try:
            import httpx

            headers = {"Accept": "application/vnd.github+json"}
            gh_token = getattr(settings, "github_token", None)
            if gh_token:
                headers["Authorization"] = f"Bearer {gh_token}"

            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(
                    "https://api.github.com/search/code",
                    params={"q": query, "per_page": max_results},
                    headers=headers,
                )
                resp.raise_for_status()
                data = resp.json()

            docs = []
            for item in data.get("items", []):
                content = item.get("text_matches", [{}])[0].get("fragment", "")
                docs.append(
                    Document(
                        id=item.get("sha", item.get("url", "")),
                        content=content,
                        metadata={
                            "file_path": item.get("path"),
                            "repo": item.get("repository", {}).get("full_name"),
                            "url": item.get("html_url"),
                        },
                        source=RetrievalSource.CODE_SEARCH,
                    )
                )
            logger.debug("Code search returned %d results for: %r", len(docs), query[:60])
            return docs
        except Exception as exc:
            logger.error("Code search failed: %s", exc)
            return []
