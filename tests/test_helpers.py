# ---------------------------------------------------------------------------------------
# test_helpers.py - tests for the small helper functions (no web server needed).
#
# Project stage: Stage 5, Part A.
# In C# terms: plain unit tests of static helper methods.
# ---------------------------------------------------------------------------------------
from types import SimpleNamespace

import httpx
import main
import pytest
from conftest import FAKE_CHUNKS, fake_interaction
from google.genai._interactions_errors import AuthenticationError, RateLimitError
from rag_demo import build_prompt, normalize
from tenacity import wait_none


def test_normalize_ignores_backticks_and_spacing():
    assert normalize("Use  `app.UseRouting()`\n first") == "Use app.UseRouting() first"


def test_cost_of_one_million_tokens_each():
    # 1M input tokens ($0.30) + 1M output tokens ($2.50) = $2.80
    assert main.estimate_cost(1_000_000, 1_000_000) == pytest.approx(2.80)


def test_prompt_numbers_the_sources_from_1():
    prompt = build_prompt("Why?", FAKE_CHUNKS)
    assert "[1] Middleware > Middleware order" in prompt
    assert "[2] Dependency injection > Service lifetimes" in prompt
    assert prompt.endswith("Question: Why?")


def test_stream_prompt_tells_the_model_what_to_say_when_not_found():
    assert main.NOT_FOUND_TEXT in main.build_stream_prompt("Why?", FAKE_CHUNKS)


def test_sources_footer_lists_each_url():
    footer = main.sources_footer(FAKE_CHUNKS)
    assert f"[1] {FAKE_CHUNKS[0]['url']}" in footer
    assert f"[2] {FAKE_CHUNKS[1]['url']}" in footer


# --- The retry rule (like testing a Polly policy) ---
# We replace the Gemini client with a fake that fails a few times, and turn off the
# waiting between tries (wait_none) so the test runs instantly.


class FlakyGemini:
    """A fake Gemini client: throws the given errors first, then answers."""

    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = 0
        self.interactions = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return fake_interaction("{}")


def fake_response(status: int) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("POST", "https://example.test"))


def test_rate_limit_is_retried_then_succeeds(monkeypatch):
    busy = RateLimitError("busy", response=fake_response(429), body=None)
    fake = FlakyGemini([busy, busy])
    monkeypatch.setattr(main, "client", fake)

    main.call_gemini.retry_with(wait=wait_none())("prompt")

    assert fake.calls == 3  # failed, failed, then worked


def test_bad_key_is_not_retried(monkeypatch):
    fake = FlakyGemini([AuthenticationError("bad key", response=fake_response(401), body=None)])
    monkeypatch.setattr(main, "client", fake)

    with pytest.raises(AuthenticationError):
        main.call_gemini.retry_with(wait=wait_none())("prompt")

    assert fake.calls == 1  # gave up at once
