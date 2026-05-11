from __future__ import annotations

import logging
from functools import lru_cache

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

logger = logging.getLogger(__name__)


def _build_provider() -> TracerProvider:
    from app.config import get_settings

    settings = get_settings()
    resource = Resource.create({"service.name": settings.app_name})
    provider = TracerProvider(resource=resource)

    if settings.otlp_endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (  # type: ignore[import]
                OTLPSpanExporter,
            )
            exporter = OTLPSpanExporter(endpoint=settings.otlp_endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))
            logger.info("OTLP exporter configured → %s", settings.otlp_endpoint)
        except ImportError:
            logger.warning("opentelemetry-exporter-otlp not installed; using console exporter")
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    elif settings.debug:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(provider)
    return provider


@lru_cache
def get_tracer() -> trace.Tracer:
    _build_provider()
    return trace.get_tracer("production-ai-app")
