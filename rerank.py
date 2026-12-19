"""Reranking: fetch more candidates than needed, then let Gemini put them in order of usefulness.

Search scores each chunk on its own, quickly. A reranker reads the question and the candidates
together, so it can tell "mentions the right words" apart from "actually answers the question".
It costs one extra Gemini call per question, so it is slower and uses more quota.
"""

from google.genai._interactions_errors import APIConnectionError, InternalServerError, RateLimitError
from pydantic import BaseModel, Field, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from hybrid import hybrid_search
from search import client

MODEL = "gemini-3.5-flash-lite"
CANDIDATES = 15     # how many chunks hybrid search hands to the reranker
PREVIEW_CHARS = 700  # how much of each chunk the reranker reads, to keep the prompt small


class Ranking(BaseModel):
    order: list[int] = Field(description="Candidate numbers, most useful for answering the question first.")


def build_rerank_prompt(question: str, chunks: list[dict]) -> str:
    candidates = "\n\n".join(
        f"[{i}] {c['title']} > {c['heading']}\n{c['text'][:PREVIEW_CHARS]}" for i, c in enumerate(chunks, start=1)
    )
    return (
        "You rank search results. Read the question and the numbered candidates. "
        "Return the candidate numbers ordered from most to least useful for answering the question. "
        "Put candidates that directly answer it first.\n\n"
        f"Question: {question}\n\nCandidates:\n{candidates}"
    )


@retry(retry=retry_if_exception_type((APIConnectionError, RateLimitError, InternalServerError)),
       stop=stop_after_attempt(5), wait=wait_exponential(min=5, max=60), reraise=True)
def ask_for_ranking(prompt: str):
    return client.interactions.create(
        model=MODEL,
        input=prompt,
        response_format={"type": "text", "mime_type": "application/json", "schema": Ranking.model_json_schema()},
        timeout=60,
    )


def rerank_search(question: str, top_k: int = 5) -> list[tuple[float, dict]]:
    candidates = [chunk for _, chunk in hybrid_search(question, CANDIDATES)]
    interaction = ask_for_ranking(build_rerank_prompt(question, candidates))
    try:
        order = Ranking.model_validate_json(interaction.output_text).order
    except ValidationError:
        order = []

    # Keep only valid, unique numbers; anything the model skipped keeps its hybrid order after them.
    seen: list[int] = []
    for n in order:
        if 1 <= n <= len(candidates) and n not in seen:
            seen.append(n)
    seen += [n for n in range(1, len(candidates) + 1) if n not in seen]

    best = seen[:top_k]
    return [(1 / rank, candidates[n - 1]) for rank, n in enumerate(best, start=1)]
