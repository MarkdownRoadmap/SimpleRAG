# AGENTS.md — Agent Architecture Reference

## Agent Components

### DocumentGrader (`app/agents/document_grader.py`)
- **Role**: LLM-based relevance scorer for retrieved documents
- **Input**: `query: str`, `documents: list[Document]`
- **Output**: `list[GradedDocument]` with `grade` (relevant/not_relevant) and `confidence`
- **Runs**: Concurrently via `asyncio.gather`
- **Prompt**: `document_grader` template in registry

### QueryDecomposer (`app/agents/query_decomposer.py`)
- **Role**: Breaks complex queries into atomic sub-questions
- **Input**: `query: str`
- **Output**: `list[str]` of sub-queries (max `config.max_query_decomposition_depth`)
- **Trigger**: `needs_decomposition()` heuristic (query length > 100 chars or 2+ conjunctions)
- **Prompt**: `query_decomposer` template in registry

### AdaptiveRouter (`app/agents/adaptive_router.py`)
- **Role**: Mid-pipeline fallback when graded docs are insufficient
- **Fallback chain**:
  1. Rewrite query → retry vector DB
  2. Fall back to web search (if `config.fallback_to_web_search=True`)
- **Trigger**: `should_fallback()` returns True when <33% of docs graded relevant

## Tool Definitions (`app/agents/tools/`)

| Tool | File | Backend | Returns |
|------|------|---------|---------|
| VectorSearchTool | `vector_search.py` | Qdrant via HybridRetriever | `list[Document]` |
| WebSearchTool | `web_search.py` | Tavily API | `list[Document]` |
| CodeSearchTool | `code_search.py` | GitHub API | `list[Document]` |

## Pipeline Flow
```
QueryRequest
  → InputGuard.validate()
  → QueryRewriter.rewrite()
  → QueryRouter.route()
  → [VectorSearch | WebSearch | CodeSearch]
  → ContentFilter.filter_documents()
  → DocumentGrader.grade_all()
  → [AdaptiveRouter.fallback_retrieve() if needed]
  → Reranker.rerank()
  → LLM generate()
  → OutputFilter.filter()
  → QueryResponse
```

## Expected Agent Behaviors for AI Coding Assistants
- When adding a new tool: implement in `app/agents/tools/`, add to `QueryRouter._rule_based_route()` if applicable, add to `RAGPipeline._retrieve()`
- When adding a new prompt: define in `app/prompts/templates.py`, register in `ALL_TEMPLATES`, use via `registry.format()`
- When changing routing logic: update `_RULE_PATTERNS` in `query_router.py` and add a test in `tests/test_routing.py`
- Never bypass the security guards — always route through `InputGuard` and `OutputFilter`
