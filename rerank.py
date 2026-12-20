# =============================================================================
# rerank.py - let Gemini put the search results in the best order
# =============================================================================
# What it does:
#   Takes the top 15 results from hybrid search, shows them to Gemini together
#   with the question, and asks it to sort them from most to least useful.
#   Returns the new top 5.
#
# Project stage: Stage 2, Part E (better search). Search MRR went from 0.91 to 0.94.
#
# Where it sits in the flow ("answer a question, every time"):
#   main.py -> search [search.py calls THIS FILE when SEARCH_MODE=rerank,
#   and this file calls hybrid.py] -> Gemini -> answer with page name
#
# How to run it: it has no main block, so use it through search.py or the eval:
#   SEARCH_MODE=rerank python search.py "Why does middleware order matter?"
#   python run_eval.py --mode rerank --retrieval-only
#
# In C# terms: a decorator around HybridSearchService that calls an LLM to
#   re-sort the list before returning it.
# =============================================================================
"""Reranking: fetch more candidates than needed, then let Gemini put them in order of usefulness.

Search scores each chunk on its own, quickly. A reranker reads the question and the candidates
together, so it can tell "mentions the right words" apart from "actually answers the question".
It costs one extra Gemini call per question, so it is slower and uses more quota.
"""

# Error types Gemini can throw when the network fails, we hit the rate limit, or the server
# is busy (for example a 503). We retry on these.
from google.genai._interactions_errors import APIConnectionError, InternalServerError, RateLimitError
from pydantic import BaseModel, Field, ValidationError
# tenacity: a retry library (like Polly in .NET).
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from hybrid import hybrid_search
from search import client

MODEL = "gemini-3.5-flash-lite"
CANDIDATES = 15     # how many chunks hybrid search hands to the reranker
PREVIEW_CHARS = 700  # how much of each chunk the reranker reads, to keep the prompt small


# The JSON shape we ask Gemini to return: just a list of candidate numbers, best first.
# Pydantic BaseModel = like a C# record with validation. C#: record Ranking(List<int> Order);
class Ranking(BaseModel):
    order: list[int] = Field(description="Candidate numbers, most useful for answering the question first.")


# Build the prompt: instructions, the question, then candidates numbered [1] to [15].
# c['text'][:PREVIEW_CHARS] = only the first 700 characters of each chunk (fewer tokens).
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


# Call Gemini and ask for a Ranking as JSON.
# @retry is a "decorator": it wraps the function with extra behaviour, like a Polly policy
# or an ASP.NET filter attribute. Here: if one of the three error types happens, wait and
# try again, up to 5 tries in total. wait_exponential waits longer each time (5s up to 60s).
# reraise=True: if all 5 tries fail, throw the original error.
@retry(retry=retry_if_exception_type((APIConnectionError, RateLimitError, InternalServerError)),
       stop=stop_after_attempt(5), wait=wait_exponential(min=5, max=60), reraise=True)
def ask_for_ranking(prompt: str):
    return client.interactions.create(
        model=MODEL,
        input=prompt,
        response_format={"type": "text", "mime_type": "application/json", "schema": Ranking.model_json_schema()},
        timeout=60,
    )


# The function search.py calls for mode "rerank":
#   1. get 15 candidates from hybrid search
#   2. ask Gemini to order them
#   3. clean up Gemini's list (drop bad or repeated numbers, add any it forgot)
#   4. return the top 5 as (score, chunk) pairs
def rerank_search(question: str, top_k: int = 5) -> list[tuple[float, dict]]:
    candidates = [chunk for _, chunk in hybrid_search(question, CANDIDATES)]
    interaction = ask_for_ranking(build_rerank_prompt(question, candidates))
    # try/except = try/catch. If Gemini's JSON is broken, fall back to an empty order,
    # which means "keep the hybrid order".
    try:
        order = Ranking.model_validate_json(interaction.output_text).order
    except ValidationError:
        order = []

    # Keep only valid, unique numbers; anything the model skipped keeps its hybrid order after them.
    seen: list[int] = []
    for n in order:
        if 1 <= n <= len(candidates) and n not in seen:
            seen.append(n)
    # "+=" on a list adds all items (like List.AddRange). range(1, n + 1) = 1, 2, ... n.
    seen += [n for n in range(1, len(candidates) + 1) if n not in seen]

    # The score is 1 / position (1.0, 0.5, 0.33 ...) because Gemini gives an order, not scores.
    # candidates[n - 1] because candidate numbers start at 1 but lists start at 0.
    best = seen[:top_k]
    return [(1 / rank, candidates[n - 1]) for rank, n in enumerate(best, start=1)]
