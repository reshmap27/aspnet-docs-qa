# ---------------------------------------------------------------------------------------
# test_api.py - tests for the web API (main.py), with Gemini and search faked.
#
# Run all tests:   pytest
# Run one file:    pytest tests/test_api.py -v
#
# Each test has 3 parts (like Arrange / Act / Assert in xUnit):
#   1. set up a fake Gemini reply, 2. call the endpoint, 3. check the result with `assert`.
#
# Project stage: Stage 5, Part A.
# ---------------------------------------------------------------------------------------
import json

import httpx
import main
from conftest import FAKE_CHUNKS, fake_interaction
from google.genai._interactions_errors import AuthenticationError, RateLimitError


# Helper: make main.call_gemini return a fake reply with this JSON body.
def gemini_replies(monkeypatch, body: dict):
    monkeypatch.setattr(main, "call_gemini", lambda prompt: fake_interaction(json.dumps(body)))


# Helper: make main.call_gemini throw this error, as if Gemini failed.
def gemini_fails(monkeypatch, error: Exception):
    def boom(prompt):
        raise error

    monkeypatch.setattr(main, "call_gemini", boom)


# A fake HTTP response, needed to build Gemini's error objects.
def fake_response(status: int) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("POST", "https://example.test"))


# --- Health check ---


def test_root_says_hello(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Hello World"}


# --- Bad requests are stopped before any search or Gemini call (422) ---


def test_empty_question_is_rejected(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_too_long_question_is_rejected(client):
    assert client.post("/ask", json={"question": "a" * 2001}).status_code == 422


def test_missing_question_is_rejected(client):
    assert client.post("/ask", json={}).status_code == 422


# --- The happy path ---


def test_answer_with_a_real_quote_is_verified(client, monkeypatch):
    gemini_replies(
        monkeypatch,
        {
            "answer": "Middleware runs in the order it is added.",
            "found_in_sources": True,
            # Backticks and spacing are different from the source on purpose:
            # normalize() should still match it.
            "citations": [{"source": 1, "quote": "The order that middleware components are added in Program.cs"}],
        },
    )

    response = client.post("/ask", json={"question": "Why does middleware order matter?"})

    assert response.status_code == 200
    body = response.json()
    assert body["found_in_sources"] is True
    assert body["input_tokens"] == 100
    assert body["output_tokens"] == 20
    citation = body["citations"][0]
    assert citation["url"] == FAKE_CHUNKS[0]["url"]
    assert citation["verified"] is True


# --- The citation check catches mistakes from the model ---


def test_made_up_quote_is_not_verified(client, monkeypatch):
    gemini_replies(
        monkeypatch,
        {
            "answer": "Scoped services live forever.",
            "found_in_sources": True,
            "citations": [{"source": 2, "quote": "Scoped services live for the whole app."}],
        },
    )

    citation = client.post("/ask", json={"question": "How long do scoped services live?"}).json()["citations"][0]

    assert citation["url"] == FAKE_CHUNKS[1]["url"]
    assert citation["verified"] is False


def test_source_number_that_does_not_exist_gets_no_url(client, monkeypatch):
    gemini_replies(
        monkeypatch,
        {"answer": "Something.", "found_in_sources": True, "citations": [{"source": 9, "quote": "anything"}]},
    )

    citation = client.post("/ask", json={"question": "Anything?"}).json()["citations"][0]

    assert citation["url"] is None
    assert citation["verified"] is False


def test_not_found_answer_is_passed_through(client, monkeypatch):
    gemini_replies(monkeypatch, {"answer": "Not in the sources.", "found_in_sources": False, "citations": []})

    body = client.post("/ask", json={"question": "How do I bake bread?"}).json()

    assert body["found_in_sources"] is False
    assert body["citations"] == []


# --- Errors from Gemini become the right HTTP codes ---


def test_wrong_json_shape_from_gemini_gives_502(client, monkeypatch):
    monkeypatch.setattr(main, "call_gemini", lambda prompt: fake_interaction('{"not": "our shape"}'))
    assert client.post("/ask", json={"question": "Hi?"}).status_code == 502


def test_rate_limit_gives_503(client, monkeypatch):
    gemini_fails(monkeypatch, RateLimitError("too many requests", response=fake_response(429), body=None))
    assert client.post("/ask", json={"question": "Hi?"}).status_code == 503


def test_bad_api_key_gives_500(client, monkeypatch):
    gemini_fails(monkeypatch, AuthenticationError("bad key", response=fake_response(401), body=None))
    assert client.post("/ask", json={"question": "Hi?"}).status_code == 500
