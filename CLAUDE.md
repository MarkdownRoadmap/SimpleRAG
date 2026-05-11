# CLAUDE.md — Project Context for Claude Code

## What This Is
A production-grade Retrieval-Augmented Generation (RAG) agent application. It exposes a FastAPI HTTP API that accepts natural language queries, retrieves relevant documents via hybrid search, grades and reranks them, and generates grounded answers using an LLM.

## Key Architectural Decisions
- **Hybrid retrieval**: Dense (vector) + sparse (BM25) merged via RRF in `app/components/hybrid_retriever.py`
- **Self-correcting pipeline**: If graded docs are insufficient, `app/agents/adaptive_router.py` triggers fallback (rewrite → web search)
- **Semantic cache**: Embedding similarity cache in `app/services/semantic_cache.py` — check before running the pipeline
- **Three security layers**: input → content → output, all in `app/security/`
- **Prompt registry**: All LLM prompts are versioned in `app/prompts/` — never hardcode prompts inline

## Files to Prioritize
1. `app/services/rag_pipeline.py` — the main orchestrator, understand this first
2. `app/config.py` — all tunable parameters live here
3. `app/models.py` — all shared data types
4. `app/prompts/templates.py` — all prompt definitions

## Conventions (enforced by `.claude/rules/`)
- Async-first: all I/O must use `async/await`
- Full type annotations required (`mypy --strict` passes)
- Pydantic for all data I/O
- No hardcoded secrets, URLs, or model names
- Structured logging only (`logger.info(...)` not `print(...)`)
- Every new module needs a test in `tests/`

## Running Locally
```bash
docker-compose up -d redis qdrant postgres
cp .env.example .env  # fill in OPENAI_API_KEY
uvicorn app.main:app --reload
```

## Running Tests
```bash
pytest tests/ -v
```
