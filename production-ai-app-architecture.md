# Production AI App — Full Architecture Prompt

You are a senior AI systems architect. Scaffold a **production-grade RAG agent application** called `production-ai-app` using the following exact directory structure, conventions, and responsibilities. Every module listed below must be implemented with real, working code — no placeholders.

---

## Project Root: `production-ai-app/`

```
production-ai-app/
├── app/
│   ├── main.py
│   ├── config.py
│   ├── models.py
│   ├── Dockerfile
│   ├── components/
│   │   ├── hybrid_retriever.py
│   │   └── reranker.py
│   ├── services/
│   │   ├── rag_pipeline.py
│   │   ├── semantic_cache.py
│   │   ├── conversation.py
│   │   ├── query_rewriter.py
│   │   └── query_router.py
│   ├── prompts/
│   │   ├── templates.py
│   │   └── registry.py
│   ├── agents/
│   │   ├── document_grader.py
│   │   ├── query_decomposer.py
│   │   ├── adaptive_router.py
│   │   └── tools/
│   │       ├── vector_search.py
│   │       ├── web_search.py
│   │       └── code_search.py
│   └── security/
│       ├── input_guard.py
│       ├── content_filter.py
│       └── output_filter.py
├── evaluation/
│   ├── golden_dataset.json
│   ├── offline_eval.py
│   ├── online_monitor.py
│   └── eval_results/
├── observability/
│   ├── tracer.py
│   ├── feedback.py
│   └── cost_tracker.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── index_config/
├── scripts/
│   ├── seed.py
│   ├── migrate.py
│   └── healthcheck.py
├── frontend/
│   ├── app.py
│   ├── static/
│   ├── requirements.txt
│   └── Dockerfile
├── tests/
│   ├── test_retrieval.py
│   ├── test_cache.py
│   └── test_routing.py
├── docs/
│   ├── architecture.md
│   ├── api-reference.md
│   └── deployment.md
├── .claude/
│   └── rules/
│       ├── code-style.md
│       └── testing.md
├── CLAUDE.md
├── AGENTS.md
├── docker-compose.yml
├── pyproject.toml
└── README.md
```

---

## Module Responsibilities

### `app/` — FastAPI Entry, Config, Schemas, Containerized

- **`main.py`**: FastAPI application entry point. Register all routers (retrieval, chat, health). Include startup/shutdown lifecycle hooks, middleware (CORS, logging, rate limiting), and exception handlers.
- **`config.py`**: Pydantic `BaseSettings` config loaded from environment variables. Covers LLM provider keys, vector DB URL, cache TTL, routing thresholds, and feature flags.
- **`models.py`**: Pydantic request/response schemas for all API surfaces: `QueryRequest`, `QueryResponse`, `ChatMessage`, `RetrievalResult`, `GradedDocument`, etc.
- **`Dockerfile`**: Multi-stage Docker build. Builder stage installs dependencies; runtime stage uses a minimal Python image. Exposes port 8000. Uses non-root user.

---

### `app/components/` — Custom Retrieval: Hybrid Search + Reranking

- **`hybrid_retriever.py`**: Implements hybrid search combining dense vector retrieval (e.g., pgvector or Pinecone) and sparse BM25 keyword retrieval. Merges results using Reciprocal Rank Fusion (RRF). Configurable `top_k`, `alpha` weight between dense/sparse.
- **`reranker.py`**: Cross-encoder reranking using a model like `cross-encoder/ms-marco-MiniLM-L-6-v2` or Cohere Rerank API. Accepts a query + candidate list and returns scored, sorted documents. Includes score thresholding.

---

### `app/services/` — Core Business Logic: Pipeline, Cache, Memory, Rewriting, Routing

- **`rag_pipeline.py`**: Orchestrates the full RAG cycle: query rewrite → route → retrieve → grade → rerank → generate. Returns a structured `QueryResponse`. Handles fallback paths (e.g., web search if vector retrieval confidence is low).
- **`semantic_cache.py`**: Embedding-based semantic caching. On each query, compute similarity against cached query embeddings. Cache hit threshold configurable. Stores query, embedding, and response in Redis with TTL.
- **`conversation.py`**: Maintains per-session conversation history. Handles context window management (sliding window, summarization). Stores history in Redis keyed by `session_id`.
- **`query_rewriter.py`**: Uses an LLM to rewrite ambiguous or underspecified user queries. Supports HyDE (Hypothetical Document Embedding) and standalone question reformulation.
- **`query_router.py`**: Rule-based + LLM-assisted routing to determine the appropriate retrieval path: vector DB, web search, code search, or direct LLM answer. Uses configurable routing rules from `config.py`.

---

### `app/prompts/` — Versioned, Type-Specific, Hot-Swappable

- **`templates.py`**: Defines all prompt templates as typed dataclasses with `system`, `user`, and `context_injection` fields. Includes templates for: RAG answer, query rewrite, document grading, decomposition, routing, summarization.
- **`registry.py`**: Central prompt registry. Loads templates by name and version. Supports hot-swapping without restart by watching a config file or remote config service.

---

### `app/agents/` — Intelligence Layer: Self-Correcting Retrieval, LLM-Driven Source Selection

- **`document_grader.py`**: LLM-based grader that scores each retrieved document for relevance to the query. Returns `relevant` / `not_relevant` with a confidence score. Filters out irrelevant documents before generation.
- **`query_decomposer.py`**: Decomposes complex multi-part queries into atomic sub-queries using structured LLM output. Each sub-query is resolved independently, then results are merged.
- **`adaptive_router.py`**: Adaptive agent that re-routes mid-pipeline if retrieval quality is poor. Uses a self-reflection loop: if graded docs are insufficient, triggers fallback (web search or query rewrite + retry).

#### `app/agents/tools/` — Pluggable Tool Definitions

- **`vector_search.py`**: Tool wrapper for vector DB retrieval. Accepts query string, returns `List[Document]` with metadata and scores.
- **`web_search.py`**: Tool wrapper for live web search (e.g., Tavily, Serper, or Brave Search API). Returns structured results with URL, title, snippet.
- **`code_search.py`**: Tool wrapper for code-specific search (e.g., GitHub API, local code index). Returns code snippets with file path and line references.

---

### `app/security/` — Three Guard Layers: Input, Content, Output

- **`input_guard.py`**: Validates and sanitizes user input. Blocks prompt injection patterns, enforces max token limits, detects jailbreak attempts using a classifier or rule set.
- **`content_filter.py`**: Filters retrieved content before it reaches the LLM. Removes PII, toxic content, or policy-violating text using a combination of regex rules and an LLM classifier.
- **`output_filter.py`**: Post-generation output filter. Checks LLM response for hallucination signals, PII leakage, policy violations. Can trigger a regeneration or a safe fallback response.

---

### `evaluation/` — Golden Test Set, Offline + Online Pipelines, Tracked History

- **`golden_dataset.json`**: Curated set of query/expected-answer pairs with metadata (difficulty, domain, source type). Used as ground truth for offline evaluation.
- **`offline_eval.py`**: Runs the full pipeline against the golden dataset. Computes RAGAS metrics (faithfulness, answer relevancy, context precision/recall). Outputs results to `eval_results/`.
- **`online_monitor.py`**: Real-time quality monitoring. Samples live traffic, runs async LLM-based quality scoring, logs anomalies and metric drift to observability backend.
- **`eval_results/`**: Versioned JSON output of each evaluation run with timestamp and git SHA.

---

### `observability/` — Per-Stage Tracing, Feedback Capture, Cost Breakdown

- **`tracer.py`**: OpenTelemetry-based distributed tracing. Creates spans for each pipeline stage (rewrite, retrieve, grade, generate). Exports to Jaeger, Datadog, or Langfuse. Includes LLM-specific attributes (model, tokens, latency).
- **`feedback.py`**: Captures explicit user feedback (thumbs up/down, corrections). Stores in a feedback store (Postgres or Redis). Feeds back into evaluation and fine-tuning pipelines.
- **`cost_tracker.py`**: Tracks token usage and estimated cost per request, per user, and per pipeline stage. Aggregates daily/monthly spend. Alerts on budget thresholds.

---

### `data/` — Raw → Processed → Index Config

- **`raw/`**: Source documents in original formats (PDF, HTML, Markdown, JSON).
- **`processed/`**: Chunked, cleaned, and metadata-enriched documents ready for embedding.
- **`index_config/`**: YAML/JSON configs for vector index settings (embedding model, chunk size, overlap, metadata fields, index name).

---

### `scripts/` — Seed, Migrate, Healthcheck

- **`seed.py`**: Ingests raw data through the processing pipeline and populates the vector index. Idempotent. Supports incremental updates.
- **`migrate.py`**: Handles schema migrations for Postgres (Alembic) and vector index restructuring (re-embedding on model change).
- **`healthcheck.py`**: Verifies connectivity to all external dependencies: vector DB, Redis, LLM API, web search API. Returns structured JSON health report.

---

### `frontend/` — UI, Containerized Separately

- **`app.py`**: Streamlit or Gradio frontend. Chat interface with source citation display, feedback buttons, conversation history, and cost display.
- **`static/`**: CSS, JS, and asset overrides for frontend customization.
- **`requirements.txt`**: Frontend-only dependencies.
- **`Dockerfile`**: Separate container for the frontend service. Communicates with `app/` via internal Docker network.

---

### `tests/` — Retrieval, Cache, Routing Tests. CI-Ready.

- **`test_retrieval.py`**: Unit + integration tests for `hybrid_retriever.py` and `reranker.py`. Tests recall@k, MRR, and score distributions.
- **`test_cache.py`**: Tests semantic cache hit/miss logic, TTL expiry, and embedding similarity threshold behavior.
- **`test_routing.py`**: Tests query router decision logic across rule-based and LLM-based paths with mocked LLM responses.
- All tests use `pytest`, are async-compatible, and include fixtures for mocked external services.

---

### `docs/`

- **`architecture.md`**: System overview, data flow diagrams, component interaction map, and design decisions.
- **`api-reference.md`**: Full OpenAPI-style documentation for all endpoints, request/response schemas, and error codes.
- **`deployment.md`**: Step-by-step deployment guide for local Docker Compose, staging, and production (ECS/GKE). Includes env var reference and scaling guidance.

---

### `.claude/rules/` — AI Coding Agent Context, Rules, Project Memory

- **`code-style.md`**: Coding conventions for this project: type hints required, async-first, Pydantic for all I/O, no bare `except`, structured logging only, no hardcoded secrets.
- **`testing.md`**: Testing rules: all new modules require tests, mock external APIs in unit tests, integration tests tagged separately, coverage threshold 80%.

---

### Root Config Files

- **`CLAUDE.md`**: Project context file for Claude Code. Describes the project purpose, key architectural decisions, and which files to prioritize when navigating the codebase.
- **`AGENTS.md`**: Describes the agent architecture, how agents interact, tool definitions, and expected agent behaviors for AI coding assistants working in this repo.
- **`docker-compose.yml`**: Orchestrates all services: `app`, `frontend`, `redis`, `postgres`, `vector-db` (e.g., Qdrant). Includes health checks and dependency ordering.
- **`pyproject.toml`**: Project metadata, dependencies (FastAPI, LangChain/LlamaIndex, pydantic, openai, redis, pytest, ruff, mypy), and tool configs (ruff, mypy, pytest).
- **`README.md`**: Quick start, architecture summary, environment setup, and links to detailed docs.

---

## Implementation Constraints

1. **Async-first**: All I/O-bound operations (LLM calls, DB queries, cache reads) must use `async/await`.
2. **Type-safe**: All functions must have full type annotations. Run `mypy` in strict mode.
3. **Observable**: Every pipeline stage must emit an OpenTelemetry span with relevant attributes.
4. **Configurable**: No hardcoded model names, thresholds, or API URLs — all via `config.py`.
5. **Testable**: All external services (LLM, vector DB, Redis, web search) must be injectable/mockable.
6. **Secure**: Input and output guards must run on every request. No PII in logs.
7. **Cost-aware**: Every LLM call must log token counts to `cost_tracker.py`.
