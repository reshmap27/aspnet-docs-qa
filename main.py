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
from search import search
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ask")

client = genai.Client()

MODEL = "gemini-3.5-flash-lite"
REQUEST_TIMEOUT_SECONDS = 30

# USD per 1 million tokens on the paid tier (checked December 2026). The free tier costs 0.
PRICE_INPUT_PER_M = 0.30
PRICE_OUTPUT_PER_M = 2.50

# Approximate exchange rate, December 2026. Check a live source and update it.
USD_TO_INR = 95.0

app = FastAPI()


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class CitationOut(BaseModel):
    source: int
    url: str | None = Field(description="The doc page this quote came from. None if the source number was invalid.")
    quote: str
    verified: bool = Field(description="True if the quote really appears in that source.")


class AskResponse(BaseModel):
    answer: str
    found_in_sources: bool
    citations: list[CitationOut]
    input_tokens: int
    output_tokens: int


def estimate_cost(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * PRICE_INPUT_PER_M + output_tokens * PRICE_OUTPUT_PER_M) / 1_000_000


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


def to_http_error(e: APIError) -> HTTPException:
    if isinstance(e, (NotFoundError, AuthenticationError)):
        log.error("Gemini config error: %s %s", type(e).__name__, e)
        return HTTPException(status_code=500, detail="Server configuration problem (model or API key).")
    if isinstance(e, (APIConnectionError, RateLimitError)):
        log.warning("Gemini temporary error: %s %s", type(e).__name__, e)
        return HTTPException(status_code=503, detail="The AI service is busy or slow. Try again in a bit.")
    log.error("Gemini API error: %s %s", type(e).__name__, e)
    return HTTPException(status_code=502, detail="The AI service returned an error.")


retry_transient = retry(
    retry=retry_if_exception_type((APIConnectionError, RateLimitError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1, max=8),
    before_sleep=before_sleep_log(log, logging.WARNING),
    reraise=True,
)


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


NOT_FOUND_TEXT = "I could not find this in the ASP.NET Core docs."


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


def sources_footer(chunks: list[dict]) -> str:
    """The list sent after the streamed answer, so each [n] can be looked up."""
    lines = [f"[{i}] {c['url']}" for i, c in enumerate(chunks, start=1)]
    return "\n\nSources:\n" + "\n".join(lines)


@retry_transient
def start_gemini_stream(prompt: str):
    return client.interactions.create(
        model=MODEL,
        input=prompt,
        stream=True,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )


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


@app.get("/")
async def root():
    return {"message": "Hello World"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    start = time.perf_counter()
    try:
        chunks = [chunk for _, chunk in search(request.question, top_k=TOP_K)]
        interaction = call_gemini(build_prompt(request.question, chunks))
    except APIError as e:
        raise to_http_error(e)

    input_tokens = interaction.usage.total_input_tokens
    output_tokens = interaction.usage.total_output_tokens
    log_usage("ask", input_tokens, output_tokens, time.perf_counter() - start)

    try:
        result = CitedAnswer.model_validate_json(interaction.output_text)
    except ValidationError as e:
        log.error("Gemini returned JSON that doesn't match CitedAnswer: %s", e)
        raise HTTPException(status_code=502, detail="The AI service returned an answer in the wrong format.")

    return AskResponse(
        answer=result.answer,
        found_in_sources=result.found_in_sources,
        citations=check_citations(result, chunks),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


@app.post("/ask/stream")
def ask_stream(request: AskRequest):
    start = time.perf_counter()
    try:
        chunks = [chunk for _, chunk in search(request.question, top_k=TOP_K)]
        stream = start_gemini_stream(build_stream_prompt(request.question, chunks))
    except APIError as e:
        raise to_http_error(e)
    return StreamingResponse(stream_answer(stream, start, chunks), media_type="text/plain")