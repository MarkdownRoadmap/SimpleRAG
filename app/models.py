from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


# ── Enums ─────────────────────────────────────────────────────────────────────

class RetrievalSource(str, Enum):
    VECTOR_DB = "vector_db"
    WEB_SEARCH = "web_search"
    CODE_SEARCH = "code_search"
    LLM_DIRECT = "llm_direct"


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class GradeLabel(str, Enum):
    RELEVANT = "relevant"
    NOT_RELEVANT = "not_relevant"


class FeedbackType(str, Enum):
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    CORRECTION = "correction"


# ── Documents ─────────────────────────────────────────────────────────────────

class Document(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float | None = None
    source: RetrievalSource = RetrievalSource.VECTOR_DB


class GradedDocument(BaseModel):
    document: Document
    grade: GradeLabel
    confidence: float = Field(ge=0.0, le=1.0)


class RetrievalResult(BaseModel):
    query: str
    documents: list[Document]
    source: RetrievalSource
    latency_ms: float
    total_candidates: int


# ── Chat / Query ──────────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: MessageRole
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=8192)
    session_id: str = Field(default_factory=lambda: str(uuid4()))
    user_id: str | None = None
    filters: dict[str, Any] = Field(default_factory=dict)
    stream: bool = False


class QueryResponse(BaseModel):
    query_id: str = Field(default_factory=lambda: str(uuid4()))
    original_query: str
    rewritten_query: str | None = None
    answer: str
    sources: list[Document]
    retrieval_source: RetrievalSource
    graded_documents: list[GradedDocument] = Field(default_factory=list)
    session_id: str
    latency_ms: float
    token_usage: TokenUsage | None = None
    cached: bool = False


# ── Tokens / Cost ─────────────────────────────────────────────────────────────

class TokenUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float


# ── Feedback ──────────────────────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    query_id: str
    session_id: str
    feedback_type: FeedbackType
    correction: str | None = None
    user_id: str | None = None


class FeedbackRecord(FeedbackRequest):
    id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ── Health ────────────────────────────────────────────────────────────────────

class ServiceHealth(BaseModel):
    name: str
    healthy: bool
    latency_ms: float | None = None
    error: str | None = None


class HealthResponse(BaseModel):
    status: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    services: list[ServiceHealth]
