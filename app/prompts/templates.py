from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    version: str
    system: str
    user_template: str
    context_injection: str = ""


# ── Templates ─────────────────────────────────────────────────────────────────

RAG_ANSWER_V1 = PromptTemplate(
    name="rag_answer",
    version="1.0",
    system=(
        "You are a precise and helpful AI assistant. Answer the user's question "
        "using ONLY the provided context. If the context does not contain enough "
        "information, say so clearly. Do not fabricate facts."
    ),
    context_injection="Context:\n{context}\n",
    user_template="Question: {query}",
)

QUERY_REWRITE_V1 = PromptTemplate(
    name="query_rewrite",
    version="1.0",
    system=(
        "You are a query optimization assistant. Rewrite the given query to be "
        "clearer, more specific, and better suited for document retrieval. "
        "Return ONLY the rewritten query, no explanation."
    ),
    user_template="Original query: {query}",
)

HYDE_V1 = PromptTemplate(
    name="hyde",
    version="1.0",
    system=(
        "You are a document generation assistant. Write a short hypothetical document "
        "passage that would perfectly answer the given question. "
        "Write the passage directly, without preamble."
    ),
    user_template="Question: {query}",
)

DOCUMENT_GRADER_V1 = PromptTemplate(
    name="document_grader",
    version="1.0",
    system=(
        "You are a relevance grading assistant. Given a user query and a document, "
        "determine if the document is relevant to answering the query. "
        'Respond with JSON: {"grade": "relevant" | "not_relevant", "confidence": 0.0-1.0}'
    ),
    user_template="Query: {query}\n\nDocument:\n{document}",
)

QUERY_DECOMPOSER_V1 = PromptTemplate(
    name="query_decomposer",
    version="1.0",
    system=(
        "You are a query decomposition assistant. Break down complex queries into "
        "simpler atomic sub-queries that can be answered independently. "
        'Respond with JSON: {"sub_queries": ["query1", "query2", ...]}'
    ),
    user_template="Complex query: {query}",
)

ROUTER_V1 = PromptTemplate(
    name="router",
    version="1.0",
    system=(
        "You are a query routing assistant. Classify the query into one of these routes: "
        "'vector_db' (factual/domain questions), 'web_search' (current events/recent info), "
        "'code_search' (code/technical implementation), 'llm_direct' (general/conversational). "
        'Respond with JSON: {"route": "<route>", "confidence": 0.0-1.0, "reasoning": "..."}'
    ),
    user_template="Query: {query}",
)

SUMMARIZE_V1 = PromptTemplate(
    name="summarize",
    version="1.0",
    system=(
        "You are a summarization assistant. Summarize the provided conversation history "
        "into a concise paragraph preserving key facts and context."
    ),
    user_template="Conversation history:\n{history}",
)

ALL_TEMPLATES: list[PromptTemplate] = [
    RAG_ANSWER_V1,
    QUERY_REWRITE_V1,
    HYDE_V1,
    DOCUMENT_GRADER_V1,
    QUERY_DECOMPOSER_V1,
    ROUTER_V1,
    SUMMARIZE_V1,
]
