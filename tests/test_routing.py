from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.models import RetrievalSource
from app.services.query_router import QueryRouter


@pytest.mark.asyncio
async def test_rule_based_routes_web_search_for_recent():
    router = QueryRouter()
    source, confidence = await router.route("What are the latest AI news today?")
    assert source == RetrievalSource.WEB_SEARCH
    assert confidence == 1.0


@pytest.mark.asyncio
async def test_rule_based_routes_code_search():
    router = QueryRouter()
    source, confidence = await router.route("Show me a Python function to parse JSON")
    assert source == RetrievalSource.CODE_SEARCH
    assert confidence == 1.0


@pytest.mark.asyncio
async def test_rule_based_routes_llm_direct_for_greeting():
    router = QueryRouter()
    source, confidence = await router.route("Hello, who are you?")
    assert source == RetrievalSource.LLM_DIRECT
    assert confidence == 1.0


@pytest.mark.asyncio
async def test_llm_route_vector_db_fallback():
    router = QueryRouter()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock(message=MagicMock(content=json.dumps({
        "route": "vector_db",
        "confidence": 0.85,
        "reasoning": "factual domain question"
    })))]

    with patch("app.services.query_router.AsyncOpenAI") as MockOpenAI:
        instance = MockOpenAI.return_value
        instance.chat = MagicMock()
        instance.chat.completions = MagicMock()
        instance.chat.completions.create = AsyncMock(return_value=mock_response)

        source, confidence = await router.route("What is transformer architecture?")

    assert source == RetrievalSource.VECTOR_DB
    assert confidence == 0.85


@pytest.mark.asyncio
async def test_llm_route_handles_parse_error_gracefully():
    router = QueryRouter()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock(message=MagicMock(content="not valid json {{{"))]

    with patch("app.services.query_router.AsyncOpenAI") as MockOpenAI:
        instance = MockOpenAI.return_value
        instance.chat.completions.create = AsyncMock(return_value=mock_response)

        source, confidence = await router.route("Some ambiguous query without rule match xyz")

    assert source == RetrievalSource.VECTOR_DB
    assert confidence == 0.5  # degraded default
