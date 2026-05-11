# production-ai-app

A production-grade RAG (Retrieval-Augmented Generation) agent application with hybrid search, semantic caching, self-correcting retrieval, and full observability.

## Quick Start

```bash
# 1. Clone and configure
cp .env.example .env
# Fill in: OPENAI_API_KEY (required)

# 2. Start infrastructure
docker-compose up -d redis qdrant postgres

# 3. Seed vector index (optional — needs docs in data/raw/)
python scripts/seed.py

# 4. Run API
uvicorn app.main:app --reload --port 8000

# 5. Run frontend (separate terminal)
streamlit run frontend/app.py
```

## Full Docker Deployment

```bash
docker-compose up --build
# API:      http://localhost:8000
# Frontend: http://localhost:8501
# Qdrant:   http://localhost:6333
```

## Architecture

```
User → Frontend (Streamlit)
         ↓
     FastAPI (app/)
         ↓
   InputGuard → QueryRewriter → QueryRouter
         ↓
   [VectorSearch | WebSearch | CodeSearch]
         ↓
   ContentFilter → DocumentGrader → AdaptiveRouter
         ↓
   Reranker → LLM Generate → OutputFilter
         ↓
   QueryResponse + Observability
```

## Key Modules

| Module | Purpose |
|--------|---------|
| `app/services/rag_pipeline.py` | Main pipeline orchestrator |
| `app/components/hybrid_retriever.py` | Dense + sparse search with RRF |
| `app/agents/adaptive_router.py` | Self-correcting fallback logic |
| `app/services/semantic_cache.py` | Embedding-based Redis cache |
| `app/security/` | Input/content/output guard layers |
| `observability/` | Tracing, feedback, cost tracking |
| `evaluation/` | Offline RAGAS eval + online monitoring |

## Running Tests

```bash
pytest tests/ -v
```

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENAI_API_KEY` | ✅ | — | OpenAI API key |
| `REDIS_URL` | | `redis://localhost:6379/0` | Redis connection |
| `VECTOR_DB_URL` | | `http://localhost:6333` | Qdrant URL |
| `OPENAI_MODEL` | | `gpt-4o` | LLM model |
| `HYBRID_ALPHA` | | `0.5` | Dense/sparse blend |
| `TAVILY_API_KEY` | | — | For web search fallback |
| `OTLP_ENDPOINT` | | — | OpenTelemetry collector |

See `app/config.py` for the full list.

## Docs

- [Architecture](docs/architecture.md)
- [API Reference](docs/api-reference.md)
- [Deployment Guide](docs/deployment.md)
