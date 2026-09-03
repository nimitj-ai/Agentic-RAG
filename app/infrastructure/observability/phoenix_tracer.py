"""
Arize Phoenix integration for LLM observability, tracing, and prompt management.
Uses the official `phoenix.otel.register` API to send traces directly to Phoenix.
"""
import logging
from typing import Optional

from app.core.settings import Settings

logger = logging.getLogger(__name__)

_tracer_initialized = False
_tracer_provider = None


def init_phoenix_tracer() -> bool:
    """
    Initialize Arize Phoenix tracer for LLM observability.
    Uses official `phoenix.otel.register` matching the Phoenix dashboard.
    """
    global _tracer_initialized, _tracer_provider

    if _tracer_initialized:
        logger.info("Phoenix tracer already initialized.")
        return True

    phoenix_endpoint = Settings.PHOENIX_COLLECTOR_ENDPOINT.rstrip("/")

    # Method 1: Try official phoenix.otel.register
    try:
        from phoenix.otel import register

        _tracer_provider = register(
            project_name="default",
            endpoint=f"{phoenix_endpoint}/v1/traces",
        )
        _tracer_initialized = True
        logger.info(f"Phoenix tracer registered via phoenix.otel to: {phoenix_endpoint}")
        return True
    except Exception as e:
        logger.warning(f"phoenix.otel.register attempt failed ({e}), trying standard OpenTelemetry...")

    # Method 2: Standard OpenTelemetry OTLPSpanExporter
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter = OTLPSpanExporter(
            endpoint=f"{phoenix_endpoint}/v1/traces"
        )
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        trace.set_tracer_provider(provider)

        _tracer_provider = provider
        _tracer_initialized = True
        logger.info(f"Phoenix tracer initialized via OTLP to: {phoenix_endpoint}")
        return True
    except Exception as e:
        logger.warning(f"Phoenix tracer initialization failed: {e}")
        return False


def get_tracer(name: str = "fintech-rag"):
    """Get an OpenTelemetry tracer for creating spans."""
    try:
        if _tracer_provider and hasattr(_tracer_provider, "get_tracer"):
            return _tracer_provider.get_tracer(name)
        from opentelemetry import trace
        return trace.get_tracer(name)
    except Exception:
        return None
