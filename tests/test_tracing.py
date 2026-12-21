# ---------------------------------------------------------------------------------------
# test_tracing.py - checks that /ask records one span per step (Stage 5, Part D).
#
# Instead of sending spans to Jaeger, we keep them in memory and look at their names.
# In C# terms: like using an in-memory exporter to assert which Activities were started.
# ---------------------------------------------------------------------------------------
import json

import main
from conftest import fake_interaction
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

# A tracer provider can be set only once per program, so this is done once, here.
exporter = InMemorySpanExporter()
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(exporter))
trace.set_tracer_provider(provider)


def test_ask_records_search_gemini_and_citation_spans(client, monkeypatch):
    body = {"answer": "x", "found_in_sources": True, "citations": [{"source": 1, "quote": "middleware"}]}
    monkeypatch.setattr(main, "call_gemini", lambda prompt: fake_interaction(json.dumps(body), 120, 30))
    exporter.clear()

    client.post("/ask", json={"question": "Why does middleware order matter?"})

    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert {"search", "gemini", "check_citations"} <= spans.keys()
    assert spans["search"].attributes["search.chunks"] == 2
    assert spans["gemini"].attributes["gemini.input_tokens"] == 120
