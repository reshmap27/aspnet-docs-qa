# ---------------------------------------------------------------------------------------
# conftest.py - shared setup for all tests. pytest loads this file first, by itself.
#
# The big rule: the tests NEVER call Gemini and NEVER need the data/ folder.
#   - A fake API key is set before main.py is imported, so the Gemini client can be
#     created but would fail if anything tried to use it.
#   - Each test swaps search() and the Gemini call for small fakes (see the fixtures).
# So the tests are free, fast (about 1 second) and work on GitHub's machines too.
#
# Project stage: Stage 5, Part A.
#
# In C# terms: like a shared xUnit fixture plus a WebApplicationFactory<Program> with
# the real services replaced by fakes (mocks) in ConfigureTestServices.
# ---------------------------------------------------------------------------------------
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# Use a fake key. load_dotenv() in main.py never overwrites a variable that is already
# set, so your real key in .env is never used by the tests.
os.environ["GEMINI_API_KEY"] = "test-key-not-real"
# Make sure tracing stays off during tests (nothing is sent anywhere).
os.environ.pop("OTEL_EXPORTER_OTLP_ENDPOINT", None)

# Let the tests import main.py, rag_demo.py ... from the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402

# Two small fake doc chunks, shaped like the real ones in data/chunks.jsonl.
FAKE_CHUNKS = [
    {
        "title": "Middleware",
        "heading": "Middleware order",
        "url": "https://learn.microsoft.com/aspnet/core/fundamentals/middleware/#middleware-order",
        "text": "The order that middleware components are added in `Program.cs` defines the order "
        "in which the middleware components are invoked on requests.",
    },
    {
        "title": "Dependency injection",
        "heading": "Service lifetimes",
        "url": "https://learn.microsoft.com/aspnet/core/fundamentals/dependency-injection#service-lifetimes",
        "text": "Scoped services are created once per client request (connection).",
    },
]


# Build a fake Gemini reply: the same shape as the real one, with .output_text and .usage.
# SimpleNamespace(a=1) is a quick object with attribute a (like an anonymous type in C#).
def fake_interaction(output_text: str, input_tokens: int = 100, output_tokens: int = 20):
    usage = SimpleNamespace(total_input_tokens=input_tokens, total_output_tokens=output_tokens)
    return SimpleNamespace(output_text=output_text, usage=usage)


# A fixture is a setup step that a test asks for by naming it as a parameter.
# This one gives every test a test client (like HttpClient from WebApplicationFactory)
# with search() replaced by a fake that returns FAKE_CHUNKS.
# monkeypatch.setattr swaps a function for the test and puts it back afterwards.
@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "search", lambda question, top_k=5: [(0.9, c) for c in FAKE_CHUNKS])
    return TestClient(main.app)
