import logging
import time

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from google import genai
from google.genai._interactions_errors import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    NotFoundError,
    RateLimitError,
)
from pydantic import BaseModel, Field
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


class AskResponse(BaseModel):
    answer: str
    input_tokens: int
    output_tokens: int


def estimate_cost(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * PRICE_INPUT_PER_M + output_tokens * PRICE_OUTPUT_PER_M) / 1_000_000


@retry(
    retry=retry_if_exception_type((APIConnectionError, RateLimitError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1, max=8),
    before_sleep=before_sleep_log(log, logging.WARNING),
    reraise=True,
)

def call_gemini(question: str):
    return client.interactions.create(
        model=MODEL,
        input=question,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )


@app.get("/")
async def root():
    return {"message": "Hello World"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    start = time.perf_counter()
    try:
        interaction = call_gemini(request.question)
    except (NotFoundError, AuthenticationError) as e:
        log.error("Gemini config error: %s %s", type(e).__name__, e)
        raise HTTPException(status_code=500, detail="Server configuration problem (model or API key).")
    except (APIConnectionError, RateLimitError) as e:
        log.warning("Gemini temporary error: %s %s", type(e).__name__, e)
        raise HTTPException(status_code=503, detail="The AI service is busy or slow. Try again in a bit.")
    except APIError as e:
        log.error("Gemini API error: %s %s", type(e).__name__, e)
        raise HTTPException(status_code=502, detail="The AI service returned an error.")

    seconds = time.perf_counter() - start
    input_tokens = interaction.usage.total_input_tokens
    output_tokens = interaction.usage.total_output_tokens
    cost_usd = estimate_cost(input_tokens, output_tokens)
    log.info(
        "ask model=%s input_tokens=%d output_tokens=%d seconds=%.2f est_cost_usd=%.6f est_cost_inr=%.4f",
        MODEL,
        input_tokens,
        output_tokens,
        seconds,
        cost_usd,
        cost_usd * USD_TO_INR,
    )
    return AskResponse(
        answer=interaction.output_text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )