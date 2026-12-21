# ---------------------------------------------------------------------------------------
# tracing.py - a stopwatch on each step of a question (OpenTelemetry tracing).
#
# What it does: when tracing is switched on, every request to the API becomes a TRACE:
# one timeline with a bar (a SPAN) for each step, for example
#   POST /ask  3.3 s
#     search            40 ms
#     gemini           3.2 s
#     check_citations    2 ms
# The spans are sent to a trace viewer (Jaeger) that runs on your Mac in Docker.
#
# Switched on only when OTEL_EXPORTER_OTLP_ENDPOINT is set, for example
#   OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
# When it is not set (tests, CI, Kubernetes), nothing is sent and the spans cost almost nothing.
#
# Project stage: Stage 5, Part D.
#
# In C# terms: like adding OpenTelemetry in Program.cs with
#   builder.Services.AddOpenTelemetry().WithTracing(t => t.AddAspNetCoreInstrumentation().AddOtlpExporter());
# and an ActivitySource for your own spans. A span here = an Activity in .NET.
# ---------------------------------------------------------------------------------------
import os

from opentelemetry import trace

# Our "ActivitySource". main.py uses it to start its own spans:
#   with tracer.start_as_current_span("search"): ...
# Before setup_tracing() runs (or if tracing is off) these spans do nothing.
tracer = trace.get_tracer("docs-qa")


# Switch tracing on for the FastAPI app, if an endpoint is set. Returns True if it is on.
# The imports are inside the function so they load only when tracing is used.
def setup_tracing(app) -> bool:
    if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return False

    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    # The name shown in Jaeger's "Service" list.
    resource = Resource.create({"service.name": os.getenv("OTEL_SERVICE_NAME", "docs-qa")})
    provider = TracerProvider(resource=resource)
    # BatchSpanProcessor sends finished spans in the background, in small groups.
    # OTLPSpanExporter reads OTEL_EXPORTER_OTLP_ENDPOINT and sends to <endpoint>/v1/traces.
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)

    # One span per HTTP request (like AddAspNetCoreInstrumentation()).
    FastAPIInstrumentor.instrument_app(app)
    return True
