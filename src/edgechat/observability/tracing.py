from __future__ import annotations

import os

from edgechat.observability.logging import get_logger

logger = get_logger("edgechat.observability.tracing")

_tracer: object | None = None


def setup_tracing(service_name: str = "edgechat-slm") -> None:
    global _tracer

    enabled = os.environ.get("EDGECHAT_TRACING_ENABLED", "true").lower() == "true"
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")

    if not enabled or not endpoint:
        _tracer = _create_noop_tracer(service_name)
        logger.info("tracing_disabled_or_no_endpoint")
        return

    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        resource = Resource.create({"service.name": service_name})
        provider = TracerProvider(resource=resource)

        exporter = OTLPSpanExporter(endpoint=endpoint)
        processor = BatchSpanProcessor(exporter)
        provider.add_span_processor(processor)

        trace.set_tracer_provider(provider)
        _tracer = trace.get_tracer(service_name)
        logger.info("tracing_initialized", endpoint=endpoint)
    except ImportError:
        _tracer = _create_noop_tracer(service_name)
        logger.warning("opentelemetry_not_installed_tracing_disabled")


def _create_noop_tracer(service_name: str):
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        trace.set_tracer_provider(provider)
        return trace.get_tracer(service_name)
    except ImportError:
        return None


def trace_span(name: str, **attributes):
    if _tracer is None:
        setup_tracing()
    if _tracer is not None:
        return _tracer.start_span(name, attributes=attributes)
    return None
