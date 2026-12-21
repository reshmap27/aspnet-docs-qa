# ---------------------------------------------------------------------------------------
# main.py - the web app (the API) for the ASP.NET Core docs Q&A project.
#
# What it does: runs a small web server with two main endpoints. You POST a question,
# it first SEARCHES the ASP.NET Core docs for the 5 best-matching chunks, then asks
# Gemini to answer using only those chunks, with numbered citations.
#   POST /ask         -> waits for the full answer and returns it as JSON (with checked quotes)
#   POST /ask/stream  -> sends the answer back as plain text, piece by piece, as it is written
#
# Project stage: built in Stage 1, Part D (a FastAPI app that called Gemini directly),
# then extended in Stage 2, Part D to search the docs before asking Gemini (that is RAG:
# Retrieval-Augmented Generation = "look it up first, then answer").
#
# How to run:  uvicorn main:app --reload
#   (main = this file, app = the FastAPI object below, --reload = restart on code changes)
#   Then open http://127.0.0.1:8000/docs to try the endpoints in the browser.
#
# In C# terms: this is like an ASP.NET Core Minimal API Program.cs. FastAPI = the web
# framework, uvicorn = the web server that hosts it (like Kestrel).
# ---------------------------------------------------------------------------------------

# --- Imports (like `using` lines in C#) ---
# logging, time    = Python's built-in logging and timing (like ILogger and Stopwatch).
# load_dotenv      = reads the .env file into environment variables (the API key).
# FastAPI, ...     = the web framework. HTTPException = throw it to return an HTTP error code.
# genai + errors   = Google's Gemini SDK and the exceptions it can throw.
# pydantic         = data classes with validation (request/response models).
# rag_demo         = our own file: prompt builder, answer model, TOP_K (=5), normalize().
# search           = our own file: finds the doc chunks that best match a question.
# tenacity         = a retry library (like Polly in .NET).
# tracing          = our own file: OpenTelemetry spans, a stopwatch per step (Stage 5).
import logging
import time

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from google import genai
from google.genai._interactions_errors import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    NotFoundError,
    RateLimitError,
)
from pydantic import BaseModel, Field, ValidationError
from rag_demo import TOP_K, CitedAnswer, build_prompt, normalize
from search import SEARCH_MODE, search
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)
from tracing import setup_tracing, tracer

# --- Startup setup (runs once, when uvicorn loads this file) ---
# Load the API key from .env into the environment.
load_dotenv()

# Set up logging: show INFO and above, with time and level on each line.
# `log` is our logger named "ask" (like ILogger<T> from dependency injection).
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ask")

# One shared Gemini client for the whole app (like a singleton service).
client = genai.Client()

# The model that writes the answers, and how long to wait before giving up on a call.
MODEL = "gemini-3.5-flash-lite"
REQUEST_TIMEOUT_SECONDS = 30

# USD per 1 million tokens on the paid tier (checked December 2026). The free tier costs 0.
PRICE_INPUT_PER_M = 0.30
PRICE_OUTPUT_PER_M = 2.50

# Approximate exchange rate, December 2026. Check a live source and update it.
USD_TO_INR = 95.0

# Create the web app. uvicorn looks for this `app` variable ("main:app").
# Like `var app = WebApplication.Create();` in C#.
app = FastAPI()

# Stage 5, Part D: send a trace of every request to Jaeger, but only when
# OTEL_EXPORTER_OTLP_ENDPOINT is set. Otherwise this does nothing.
setup_tracing(app)


# --- Request and response models ---
# A Pydantic BaseModel is like a C# DTO / record with validation built in.
# FastAPI uses these to read the JSON body and to write the JSON response.
# `question: str = Field(min_length=1, max_length=2000)` is like a string property with
# [MinLength(1)] [MaxLength(2000)]. A bad request gets an automatic 422 error.

# The JSON body you send: {"question": "..."}
class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


# One citation in the reply: which source number, its URL, the quote, and whether we
# confirmed the quote really is in that source. `str | None` means "string or null"
# (like `string?` in C#).
class CitationOut(BaseModel):
    source: int
    url: str | None = Field(description="The doc page this quote came from. None if the source number was invalid.")
    quote: str
    verified: bool = Field(description="True if the quote really appears in that source.")


# The full JSON reply of POST /ask. list[CitationOut] is like List<CitationOut>.
class AskResponse(BaseModel):
    answer: str
    found_in_sources: bool
    citations: list[CitationOut]
    input_tokens: int
    output_tokens: int


# --- Cost and logging helpers ---

# Work out the cost in USD of one call from its token counts.
# `: int` and `-> float` are type hints (parameter and return types).
# 1_000_000 is just 1000000; the underscores only make it easier to read.
def estimate_cost(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * PRICE_INPUT_PER_M + output_tokens * PRICE_OUTPUT_PER_M) / 1_000_000


# Write one log line per request: tokens used, how long it took, and the cost in USD and
# INR. `-> None` means it returns nothing (like `void`).
# The %s / %d / %.2f markers are filled in by the values after the text (like
# structured logging placeholders in ILogger).
def log_usage(kind: str, input_tokens: int, output_tokens: int, seconds: float) -> None:
    cost_usd = estimate_cost(input_tokens, output_tokens)
    log.info(
        "%s model=%s input_tokens=%d output_tokens=%d seconds=%.2f est_cost_usd=%.6f est_cost_inr=%.4f",
        kind,
        MODEL,
        input_tokens,
        output_tokens,
        seconds,
        cost_usd,
        cost_usd * USD_TO_INR,
    )


# Turn a Gemini error into the right HTTP error for our caller, and log it.
#   - wrong model name or bad API key -> 500 (our server is set up wrong)
#   - network trouble or rate limit   -> 503 (busy, try again later)
#   - anything else from Gemini       -> 502 (the service we depend on failed)
# isinstance(e, (A, B)) means "is e an A or a B?" (like `e is A or B` in C#).
def to_http_error(e: APIError) -> HTTPException:
    if isinstance(e, (NotFoundError, AuthenticationError)):
        log.error("Gemini config error: %s %s", type(e).__name__, e)
        return HTTPException(status_code=500, detail="Server configuration problem (model or API key).")
    if isinstance(e, (APIConnectionError, RateLimitError)):
        log.warning("Gemini temporary error: %s %s", type(e).__name__, e)
        return HTTPException(status_code=503, detail="The AI service is busy or slow. Try again in a bit.")
    log.error("Gemini API error: %s %s", type(e).__name__, e)
    return HTTPException(status_code=502, detail="The AI service returned an error.")


# --- Retry rule (like a Polly retry policy) ---
# If a call fails with a TEMPORARY error (connection problem or rate limit), try again:
# at most 3 attempts in total, waiting about 1s, 2s, 4s... (max 8s) with a bit of
# randomness ("jitter") so many clients don't retry at the same moment.
# A warning is logged before each wait. reraise=True: if all 3 attempts fail, throw the
# original error. Other errors (e.g. bad API key) are NOT retried.
# We save the rule in a variable so we can put it on several functions as a decorator.
retry_transient = retry(
    retry=retry_if_exception_type((APIConnectionError, RateLimitError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1, max=8),
    before_sleep=before_sleep_log(log, logging.WARNING),
    reraise=True,
)


# Ask Gemini once and wait for the whole answer, as JSON shaped like CitedAnswer.
# `@retry_transient` is a DECORATOR: it wraps the function below with the retry rule
# above, so every call to call_gemini() retries by itself. (Similar to a C# attribute,
# but it actually changes how the function runs.)
# response_format + CitedAnswer.model_json_schema() forces the reply to be JSON in our shape.
@retry_transient
def call_gemini(prompt: str):
    return client.interactions.create(
        model=MODEL,
        input=prompt,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": CitedAnswer.model_json_schema(),
        },
        timeout=REQUEST_TIMEOUT_SECONDS,
    )


# For each citation from Gemini: is the source number valid (1..number of chunks)?
# If yes, add that chunk's URL and check that the quote really is in the chunk text.
# This catches quotes the model made up. `continue` skips to the next loop item.
# chunks[c.source - 1]: Gemini counts sources from 1, Python lists count from 0.
def check_citations(result: CitedAnswer, chunks: list[dict]) -> list[CitationOut]:
    """Turn each source number into its doc URL and check the quote really is in that chunk."""
    checked = []
    for c in result.citations:
        if not 1 <= c.source <= len(chunks):
            checked.append(CitationOut(source=c.source, url=None, quote=c.quote, verified=False))
            continue
        chunk = chunks[c.source - 1]
        verified = normalize(c.quote) in normalize(chunk["text"])
        checked.append(CitationOut(source=c.source, url=chunk["url"], quote=c.quote, verified=verified))
    return checked


# The exact sentence the model must reply with when the docs don't have the answer.
NOT_FOUND_TEXT = "I could not find this in the ASP.NET Core docs."


# Build the prompt for the streaming endpoint. Each chunk becomes a numbered source:
#   [1] Page title > Section heading
#   chunk text...
# `"\n\n".join(... for i, c in enumerate(chunks, start=1))` loops over the chunks with a
# counter starting at 1 and joins the results with blank lines (like LINQ
# Select((c, i) => ...) then string.Join). f"..." strings are like $"..." in C#.
# `list[dict]` = a list of dictionaries (like List<Dictionary<string, object>>).
def build_stream_prompt(question: str, chunks: list[dict]) -> str:
    """Like build_prompt, but asks for plain text with [1]-style markers instead of JSON."""
    sources = "\n\n".join(
        f"[{i}] {c['title']} > {c['heading']}\n{c['text']}" for i, c in enumerate(chunks, start=1)
    )
    return (
        "Answer the question using only the numbered sources below. "
        "Give a complete answer that explains why as well as what. "
        "After each claim, write the number of its source in square brackets, like [1]. "
        f"If the sources do not contain the answer, reply only: {NOT_FOUND_TEXT}\n\n"
        f"Sources:\n{sources}\n\nQuestion: {question}"
    )


# Build the "Sources:" list (number + URL) that is added after the streamed answer.
# [f"..." for i, c in ...] is a LIST COMPREHENSION: a one-line loop that builds a list
# (like chunks.Select((c, i) => $"[{i + 1}] {c.Url}").ToList()).
def sources_footer(chunks: list[dict]) -> str:
    """The list sent after the streamed answer, so each [n] can be looked up."""
    lines = [f"[{i}] {c['url']}" for i, c in enumerate(chunks, start=1)]
    return "\n\nSources:\n" + "\n".join(lines)


# Start a STREAMING call to Gemini (stream=True). It returns at once with an object we
# can loop over; the answer then arrives in small pieces. Also wrapped in the retry rule.
@retry_transient
def start_gemini_stream(prompt: str):
    return client.interactions.create(
        model=MODEL,
        input=prompt,
        stream=True,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )


# Read Gemini's stream and pass each text piece on to the caller as soon as it arrives.
# `yield` makes this a GENERATOR: it hands back one value at a time and pauses until the
# next one is asked for (like `yield return` in a C# IEnumerable<string> method).
# FastAPI's StreamingResponse loops over it and sends each piece to the browser.
# Event types we care about:
#   "step.delta" with delta.type "text" -> a new piece of answer text
#   "interaction.completed"             -> the end; it carries the token counts
# At the end: add the Sources list (unless the answer was "not found") and log the cost.
# If Gemini fails mid-answer, we can't send an HTTP error code any more (the reply has
# already started), so we send a short error message as text and stop.
def stream_answer(stream, start: float, chunks: list[dict]):
    input_tokens = 0
    output_tokens = 0
    answer = ""
    try:
        for event in stream:
            if event.event_type == "step.delta" and event.delta.type == "text":
                answer += event.delta.text
                yield event.delta.text
            elif event.event_type == "interaction.completed":
                usage = event.interaction.usage
                input_tokens = usage.total_input_tokens
                output_tokens = usage.total_output_tokens
    except APIError as e:
        log.error("Gemini stream stopped early: %s %s", type(e).__name__, e)
        yield "\n[The AI service stopped early. Try again.]"
        return
    if NOT_FOUND_TEXT not in answer:
        yield sources_footer(chunks)
    log_usage("ask_stream", input_tokens, output_tokens, time.perf_counter() - start)


# Search the docs and keep only the chunks (search() returns (score, chunk) pairs).
# Wrapped in a span called "search", so the trace shows how long the search took.
# span.set_attribute adds a label to the bar in Jaeger (like Activity.SetTag in C#).
def find_chunks(question: str) -> list[dict]:
    with tracer.start_as_current_span("search") as span:
        span.set_attribute("search.mode", SEARCH_MODE)
        chunks = [chunk for _, chunk in search(question, top_k=TOP_K)]
        span.set_attribute("search.chunks", len(chunks))
        return chunks


# --- Endpoints ---
# `@app.get("/")` is a decorator that registers the function as the handler for
# GET /  (like app.MapGet("/", ...) in a C# Minimal API).
# `async def` makes it an async function (like `async Task<...>`). FastAPI turns the
# returned dict into JSON.
@app.get("/")
async def root():
    return {"message": "Hello World"}


# POST /ask - the full RAG flow, answer returned as one JSON object.
# FastAPI reads the JSON body into `request` (an AskRequest) and validates it.
# response_model=AskResponse tells FastAPI the shape of the reply (also shown in /docs).
# This is a plain `def`, not `async def`: FastAPI runs it on a worker thread, which is
# right here because the Gemini call blocks while it waits.
# Steps:
#   1. find_chunks() searches the docs for the 5 best chunks.
#   2. Build the numbered-sources prompt and call Gemini (with retries).
#   3. Log tokens, time and cost.
#   4. Parse Gemini's JSON into a CitedAnswer; if the shape is wrong, return 502.
#   5. Check each citation, then return the AskResponse.
# `raise` = `throw` in C#. Raising HTTPException makes FastAPI send that status code.
@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    start = time.perf_counter()
    try:
        chunks = find_chunks(request.question)
        # The "gemini" span times the model call, including any retries.
        with tracer.start_as_current_span("gemini") as span:
            span.set_attribute("gemini.model", MODEL)
            interaction = call_gemini(build_prompt(request.question, chunks))
            input_tokens = interaction.usage.total_input_tokens
            output_tokens = interaction.usage.total_output_tokens
            span.set_attribute("gemini.input_tokens", input_tokens)
            span.set_attribute("gemini.output_tokens", output_tokens)
    except APIError as e:
        raise to_http_error(e)

    log_usage("ask", input_tokens, output_tokens, time.perf_counter() - start)

    try:
        result = CitedAnswer.model_validate_json(interaction.output_text)
    except ValidationError as e:
        log.error("Gemini returned JSON that doesn't match CitedAnswer: %s", e)
        raise HTTPException(status_code=502, detail="The AI service returned an answer in the wrong format.")

    with tracer.start_as_current_span("check_citations"):
        citations = check_citations(result, chunks)

    return AskResponse(
        answer=result.answer,
        found_in_sources=result.found_in_sources,
        citations=citations,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


# POST /ask/stream - same search step, but the answer is streamed as plain text.
# Errors that happen BEFORE streaming starts (search or starting the call) still become
# normal HTTP errors. After that, stream_answer() sends the pieces one by one.
# StreamingResponse is like writing to Response.Body bit by bit and flushing in C#.
@app.post("/ask/stream")
def ask_stream(request: AskRequest):
    start = time.perf_counter()
    try:
        chunks = find_chunks(request.question)
        stream = start_gemini_stream(build_stream_prompt(request.question, chunks))
    except APIError as e:
        raise to_http_error(e)
    return StreamingResponse(stream_answer(stream, start, chunks), media_type="text/plain")
