import hashlib
import json
import math
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client()

MODEL = "gemini-embedding-001"
DIMENSIONS = 768
DATA_FILE = Path("data/chunks.jsonl")
QUERY_CACHE_FILE = Path("data/query_cache.jsonl")

# Which search to use: "vector" (plain file), "chroma", "hybrid" or "rerank".
SEARCH_MODE = os.getenv("SEARCH_MODE", "vector")


def _load_query_cache() -> dict[str, list[float]]:
    if not QUERY_CACHE_FILE.exists():
        return {}
    with QUERY_CACHE_FILE.open() as f:
        return {row["hash"]: row["embedding"] for row in map(json.loads, f)}


_query_cache = _load_query_cache()


def embed_question(question: str) -> list[float]:
    """Embed a question, reusing saved numbers so the same question never costs quota twice."""
    key = hashlib.sha256(question.encode("utf-8")).hexdigest()
    if key in _query_cache:
        return _query_cache[key]
    response = client.models.embed_content(
        model=MODEL,
        contents=[question],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=DIMENSIONS),
    )
    vector = response.embeddings[0].values
    _query_cache[key] = vector
    QUERY_CACHE_FILE.parent.mkdir(exist_ok=True)
    with QUERY_CACHE_FILE.open("a") as f:
        f.write(json.dumps({"hash": key, "embedding": vector}) + "\n")
    return vector


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


_chunks: list[dict] | None = None


def load_chunks() -> list[dict]:
    """Read the pantry once and keep it in memory."""
    global _chunks
    if _chunks is None:
        with DATA_FILE.open() as f:
            _chunks = [json.loads(line) for line in f]
    return _chunks


def vector_search(question: str, top_k: int = 5) -> list[tuple[float, dict]]:
    """Meaning search over the plain file: compare the question with every chunk."""
    question_vector = embed_question(question)
    scored = [(cosine(question_vector, c["embedding"]), c) for c in load_chunks()]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:top_k]


def search(question: str, top_k: int = 5, mode: str | None = None) -> list[tuple[float, dict]]:
    """Return the top_k chunks for a question, as (score, chunk) pairs, using the chosen search mode."""
    mode = mode or SEARCH_MODE
    if mode == "vector":
        return vector_search(question, top_k)
    if mode == "chroma":
        from vector_store import chroma_search

        return chroma_search(embed_question(question), top_k)
    if mode == "hybrid":
        from hybrid import hybrid_search

        return hybrid_search(question, top_k)
    if mode == "rerank":
        from rerank import rerank_search

        return rerank_search(question, top_k)
    raise ValueError(f"Unknown SEARCH_MODE: {mode}")


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Why does middleware order matter?"
    print("Question:", question, f"(mode: {SEARCH_MODE})")
    print()
    for score, chunk in search(question):
        print(f"{score:.3f}  {chunk['title']} > {chunk['heading']}")
        print("       ", chunk["url"])
        print("       ", chunk["text"][:160].replace("\n", " "))
        print()
