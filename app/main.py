from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import redis.asyncio as aioredis
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.models import FeedbackRequest, HealthResponse, QueryRequest, QueryResponse, ServiceHealth
from app.services.rag_pipeline import RAGPipeline
from app.security.input_guard import InputGuard
from app.security.output_filter import OutputFilter
from observability.tracer import get_tracer
from observability.feedback import FeedbackStore
from observability.cost_tracker import CostTracker

settings = get_settings()
logger = logging.getLogger(__name__)


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    logger.info("Starting %s in %s mode", settings.app_name, settings.environment)
    app.state.redis = await aioredis.from_url(settings.redis_url, decode_responses=True)
    app.state.pipeline = RAGPipeline()
    app.state.input_guard = InputGuard()
    app.state.output_filter = OutputFilter()
    app.state.feedback_store = FeedbackStore(app.state.redis)
    app.state.cost_tracker = CostTracker(app.state.redis)
    yield
    await app.state.redis.aclose()
    logger.info("Shutdown complete")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    docs_url="/docs" if settings.debug else None,
    redoc_url="/redoc" if settings.debug else None,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.debug else [],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Middleware ────────────────────────────────────────────────────────────────

@app.middleware("http")
async def add_request_timing(request: Request, call_next):  # type: ignore[no-untyped-def]
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


# ── Exception Handlers ────────────────────────────────────────────────────────

@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error"},
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.post("/query", response_model=QueryResponse, tags=["retrieval"])
async def query(request: Request, body: QueryRequest) -> QueryResponse:
    tracer = get_tracer()
    with tracer.start_as_current_span("api.query") as span:
        span.set_attribute("session_id", body.session_id)
        span.set_attribute("query_length", len(body.query))

        # Security: validate input
        sanitized = await request.app.state.input_guard.validate(body.query)
        body = body.model_copy(update={"query": sanitized})

        # Core pipeline
        response = await request.app.state.pipeline.run(body)

        # Security: validate output
        response = await request.app.state.output_filter.filter(response)

        # Track cost
        if response.token_usage:
            await request.app.state.cost_tracker.record(
                user_id=body.user_id or "anonymous",
                query_id=response.query_id,
                usage=response.token_usage,
            )

        return response


@app.post("/feedback", tags=["feedback"])
async def submit_feedback(request: Request, body: FeedbackRequest) -> dict[str, str]:
    record_id = await request.app.state.feedback_store.save(body)
    return {"id": record_id, "status": "recorded"}


@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health(request: Request) -> HealthResponse:
    from scripts.healthcheck import run_checks
    services = await run_checks(request.app.state.redis)
    overall = "healthy" if all(s.healthy for s in services) else "degraded"
    return HealthResponse(status=overall, services=services)


@app.get("/", tags=["ops"])
async def root() -> dict[str, str]:
    return {"service": settings.app_name, "version": "1.0.0"}
