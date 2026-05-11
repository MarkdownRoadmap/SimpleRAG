from __future__ import annotations

import logging
import time

from app.agents.adaptive_router import AdaptiveRouter
from app.agents.document_grader import DocumentGrader
from app.agents.query_decomposer import QueryDecomposer
from app.agents.tools.code_search import CodeSearchTool
from app.agents.tools.vector_search import VectorSearchTool
from app.agents.tools.web_search import WebSearchTool
from app.components.reranker import Reranker
from app.config import get_settings
from app.models import (
    ChatMessage,
    Document,
    MessageRole,
    QueryRequest,
    QueryResponse,
    RetrievalSource,
    TokenUsage,
)
from app.prompts.registry import registry
from app.security.content_filter import ContentFilter
from app.services.query_rewriter import QueryRewriter
from app.services.query_router import QueryRouter
from observability.tracer import get_tracer

logger = logging.getLogger(__name__)
settings = get_settings()


class RAGPipeline:
    """Orchestrates the full RAG cycle end-to-end."""

    def __init__(self) -> None:
        self.rewriter = QueryRewriter()
        self.router = QueryRouter()
        self.grader = DocumentGrader()
        self.reranker = Reranker()
        self.adaptive_router = AdaptiveRouter()
        self.decomposer = QueryDecomposer()
        self.content_filter = ContentFilter()
        self._vector_tool = VectorSearchTool()
        self._web_tool = WebSearchTool()
        self._code_tool = CodeSearchTool()

    async def run(self, request: QueryRequest) -> QueryResponse:
        tracer = get_tracer()
        start = time.perf_counter()

        with tracer.start_as_current_span("pipeline.run") as span:
            span.set_attribute("session_id", request.session_id)

            # ── Step 1: Query rewrite ──────────────────────────────────────
            with tracer.start_as_current_span("pipeline.rewrite"):
                rewritten = await self.rewriter.rewrite(request.query)

            # ── Step 2: Route ──────────────────────────────────────────────
            with tracer.start_as_current_span("pipeline.route"):
                source, confidence = await self.router.route(rewritten)

            # ── Step 3: Retrieve ───────────────────────────────────────────
            with tracer.start_as_current_span("pipeline.retrieve") as r_span:
                r_span.set_attribute("source", source.value)
                docs = await self._retrieve(rewritten, source)

            # ── Step 4: Content filter ─────────────────────────────────────
            docs = self.content_filter.filter_documents(docs)

            # ── Step 5: Grade ──────────────────────────────────────────────
            with tracer.start_as_current_span("pipeline.grade"):
                graded = await self.grader.grade_all(rewritten, docs)

            # ── Step 6: Adaptive fallback if needed ────────────────────────
            attempt = 0
            while self.adaptive_router.should_fallback(graded) and attempt < 2:
                attempt += 1
                with tracer.start_as_current_span(f"pipeline.fallback.{attempt}"):
                    logger.info("Adaptive fallback attempt %d", attempt)
                    docs, source = await self.adaptive_router.fallback_retrieve(
                        rewritten, source, attempt
                    )
                    docs = self.content_filter.filter_documents(docs)
                    graded = await self.grader.grade_all(rewritten, docs)

            # ── Step 7: Rerank ─────────────────────────────────────────────
            relevant_docs = self.grader.filter_relevant(graded)
            with tracer.start_as_current_span("pipeline.rerank"):
                reranked = await self.reranker.rerank(rewritten, relevant_docs)

            # ── Step 8: Generate ───────────────────────────────────────────
            with tracer.start_as_current_span("pipeline.generate"):
                answer, token_usage = await self._generate(rewritten, reranked, request)

            latency_ms = (time.perf_counter() - start) * 1000
            span.set_attribute("latency_ms", latency_ms)
            span.set_attribute("total_tokens", token_usage.total_tokens if token_usage else 0)

            return QueryResponse(
                original_query=request.query,
                rewritten_query=rewritten,
                answer=answer,
                sources=reranked or docs[:3],
                retrieval_source=source,
                graded_documents=graded,
                session_id=request.session_id,
                latency_ms=latency_ms,
                token_usage=token_usage,
            )

    async def _retrieve(self, query: str, source: RetrievalSource) -> list[Document]:
        if source == RetrievalSource.WEB_SEARCH:
            return await self._web_tool.search(query)
        elif source == RetrievalSource.CODE_SEARCH:
            return await self._code_tool.search(query)
        elif source == RetrievalSource.LLM_DIRECT:
            return []
        else:
            return await self._vector_tool.search(query)

    async def _generate(
        self,
        query: str,
        docs: list[Document],
        request: QueryRequest,
    ) -> tuple[str, TokenUsage | None]:
        from openai import AsyncOpenAI

        context = "\n\n".join(
            f"[Source {i+1}]: {doc.content}" for i, doc in enumerate(docs[:5])
        )
        system, user_msg = registry.format("rag_answer", query=query, context=context)

        client = AsyncOpenAI(api_key=settings.openai_api_key)
        resp = await client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_msg},
            ],
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
        answer = resp.choices[0].message.content or ""
        usage = resp.usage

        token_usage: TokenUsage | None = None
        if usage:
            cost = self._estimate_cost(usage.prompt_tokens, usage.completion_tokens)
            token_usage = TokenUsage(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
                estimated_cost_usd=cost,
            )
        return answer, token_usage

    @staticmethod
    def _estimate_cost(prompt_tokens: int, completion_tokens: int) -> float:
        # GPT-4o pricing as of 2024 (update as needed)
        input_cost = prompt_tokens * 5e-6
        output_cost = completion_tokens * 15e-6
        return round(input_cost + output_cost, 8)
