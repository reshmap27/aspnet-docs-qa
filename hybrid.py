"""Hybrid search: combine meaning search (embeddings) with keyword search (BM25).

Meaning search is good at "how do I run work in the background?" even when the docs use other words.
Keyword search is good at exact names like IHttpClientFactory or UseExceptionHandler,
which embeddings can blur. Using both covers each one's blind spot.
"""

import re

from rank_bm25 import BM25Okapi

from search import embed_question, load_chunks
from vector_store import chroma_search

CANDIDATES = 30  # how many results to take from each search before combining
RRF_K = 60       # standard constant for Reciprocal Rank Fusion

_bm25: BM25Okapi | None = None


def tokenize(text: str) -> list[str]:
    """Split text into lowercase words, keeping names like UseRouting or ASPNETCORE_ENVIRONMENT whole."""
    return re.findall(r"[a-z0-9_]+", text.lower())


def keyword_index() -> BM25Okapi:
    """Build the BM25 keyword index once, from each chunk's title, heading and text."""
    global _bm25
    if _bm25 is None:
        docs = [tokenize(f"{c['title']} {c['heading']} {c['text']}") for c in load_chunks()]
        _bm25 = BM25Okapi(docs)
    return _bm25


def keyword_search(question: str, top_k: int) -> list[dict]:
    scores = keyword_index().get_scores(tokenize(question))
    best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [load_chunks()[i] for i in best]


def hybrid_search(question: str, top_k: int = 5) -> list[tuple[float, dict]]:
    """Reciprocal Rank Fusion: each list gives a chunk 1 / (60 + its rank); add the two up.

    Ranks are used instead of raw scores because a cosine score (0 to 1) and a BM25 score (0 to 30+)
    are on different scales and can't be added directly.
    """
    meaning = [chunk for _, chunk in chroma_search(embed_question(question), CANDIDATES)]
    keywords = keyword_search(question, CANDIDATES)

    fused: dict[str, float] = {}
    by_id: dict[str, dict] = {}
    for results in (meaning, keywords):
        for rank, chunk in enumerate(results, start=1):
            fused[chunk["chunk_id"]] = fused.get(chunk["chunk_id"], 0.0) + 1 / (RRF_K + rank)
            by_id[chunk["chunk_id"]] = chunk

    best = sorted(fused, key=fused.get, reverse=True)[:top_k]
    return [(fused[i], by_id[i]) for i in best]
