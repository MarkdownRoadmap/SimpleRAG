from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── App ──────────────────────────────────────────────────────────────────
    app_name: str = "production-ai-app"
    environment: Literal["development", "staging", "production"] = "development"
    debug: bool = False
    log_level: str = "INFO"

    # ── LLM ──────────────────────────────────────────────────────────────────
    openai_api_key: str = Field(..., description="OpenAI API key")
    openai_model: str = "gpt-4o"
    openai_embedding_model: str = "text-embedding-3-small"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 2048

    # ── Vector DB ────────────────────────────────────────────────────────────
    vector_db_url: str = "http://localhost:6333"
    vector_db_collection: str = "documents"
    vector_db_api_key: str | None = None
    embedding_dim: int = 1536

    # ── Redis ─────────────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 3600
    semantic_cache_threshold: float = 0.92
    conversation_ttl_seconds: int = 86400

    # ── Retrieval ────────────────────────────────────────────────────────────
    retrieval_top_k: int = 10
    rerank_top_k: int = 5
    hybrid_alpha: float = 0.5          # 0 = sparse only, 1 = dense only
    relevance_score_threshold: float = 0.7

    # ── Routing ──────────────────────────────────────────────────────────────
    routing_confidence_threshold: float = 0.75
    max_query_decomposition_depth: int = 3
    fallback_to_web_search: bool = True

    # ── Web Search ────────────────────────────────────────────────────────────
    tavily_api_key: str | None = None
    web_search_max_results: int = 5

    # ── Security ─────────────────────────────────────────────────────────────
    max_input_tokens: int = 4096
    enable_pii_filter: bool = True
    enable_jailbreak_detection: bool = True

    # ── Observability ────────────────────────────────────────────────────────
    otlp_endpoint: str | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    cost_alert_threshold_usd: float = 100.0

    # ── Cohere (optional reranker) ────────────────────────────────────────────
    cohere_api_key: str | None = None
    use_cohere_reranker: bool = False

    @field_validator("hybrid_alpha")
    @classmethod
    def alpha_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("hybrid_alpha must be between 0 and 1")
        return v

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
