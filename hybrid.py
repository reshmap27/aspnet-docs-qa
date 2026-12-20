# =============================================================================
# hybrid.py - meaning search + keyword search, combined
# =============================================================================
# What it does:
#   Runs two searches for the same question: meaning search (embeddings, via Chroma)
#   and BM25 keyword search. Then it merges the two ranked lists with
#   Reciprocal Rank Fusion (RRF) and returns the best 5 chunks.
#
# Project stage: Stage 2, Part E (better search). Score: MRR 0.89.
#   Kept as an option ("hybrid" mode); rerank.py builds on top of it.
#
# Where it sits in the flow ("answer a question, every time"):
#   main.py -> search [search.py calls THIS FILE when SEARCH_MODE=hybrid]
#   -> Gemini -> answer with page name
#
# How to run it: it has no main block, so use it through search.py or the eval:
#   SEARCH_MODE=hybrid python search.py "What is IHttpClientFactory?"
#   python run_eval.py --mode hybrid --retrieval-only
#
# In C# terms: a HybridSearchService that calls two other services and merges
#   their results with a scoring formula, like a LINQ GroupBy + Sum + OrderBy.
# =============================================================================
"""Hybrid search: combine meaning search (embeddings) with keyword search (BM25).

Meaning search is good at "how do I run work in the background?" even when the docs use other words.
Keyword search is good at exact names like IHttpClientFactory or UseExceptionHandler,
which embeddings can blur. Using both covers each one's blind spot.
"""

# re = regular expressions (like System.Text.RegularExpressions).
import re

# BM25Okapi: a classic keyword-ranking formula (like a mini search engine / Lucene score).
# It scores a chunk higher when it contains the question's words, especially rare words.
from rank_bm25 import BM25Okapi

from search import embed_question, load_chunks
from vector_store import chroma_search

CANDIDATES = 30  # how many results to take from each search before combining
RRF_K = 60       # standard constant for Reciprocal Rank Fusion

# The keyword index, built once and reused (null until first use).
_bm25: BM25Okapi | None = None


# Turn text into a list of lowercase words for keyword matching.
# re.findall returns every match of the pattern: runs of letters, digits and "_".
# C#: Regex.Matches(text.ToLower(), "[a-z0-9_]+").Select(m => m.Value).ToList()
def tokenize(text: str) -> list[str]:
    """Split text into lowercase words, keeping names like UseRouting or ASPNETCORE_ENVIRONMENT whole."""
    return re.findall(r"[a-z0-9_]+", text.lower())


# Build the BM25 index the first time it is needed, then reuse it (lazy singleton).
# Each chunk becomes a list of words from its title, heading and text.
def keyword_index() -> BM25Okapi:
    """Build the BM25 keyword index once, from each chunk's title, heading and text."""
    global _bm25
    if _bm25 is None:
        docs = [tokenize(f"{c['title']} {c['heading']} {c['text']}") for c in load_chunks()]
        _bm25 = BM25Okapi(docs)
    return _bm25


# Keyword search: get a BM25 score for every chunk, keep the top_k chunks.
# sorted(range(len(scores)), key=lambda i: scores[i], reverse=True) sorts the chunk
# positions (0, 1, 2 ...) by their score, best first.
#   C#: Enumerable.Range(0, scores.Length).OrderByDescending(i => scores[i]).Take(top_k)
def keyword_search(question: str, top_k: int) -> list[dict]:
    scores = keyword_index().get_scores(tokenize(question))
    best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [load_chunks()[i] for i in best]


# Run both searches and merge them with Reciprocal Rank Fusion.
# Example: a chunk that is #1 in meaning search and #3 in keyword search gets
#   1/(60+1) + 1/(60+3). A chunk found by only one search gets only one part.
# So chunks that BOTH searches like rise to the top.
def hybrid_search(question: str, top_k: int = 5) -> list[tuple[float, dict]]:
    """Reciprocal Rank Fusion: each list gives a chunk 1 / (60 + its rank); add the two up.

    Ranks are used instead of raw scores because a cosine score (0 to 1) and a BM25 score (0 to 30+)
    are on different scales and can't be added directly.
    """
    # Top 30 from each search (meaning search drops the score, keeps only the chunk).
    meaning = [chunk for _, chunk in chroma_search(embed_question(question), CANDIDATES)]
    keywords = keyword_search(question, CANDIDATES)

    # fused: chunk_id -> total RRF score. by_id: chunk_id -> the chunk itself.
    # Both are dictionaries (Dictionary<string, double> and Dictionary<string, Chunk>).
    fused: dict[str, float] = {}
    by_id: dict[str, dict] = {}
    for results in (meaning, keywords):
        for rank, chunk in enumerate(results, start=1):
            # fused.get(id, 0.0) = "current total, or 0 if not there yet"
            # (like dict.GetValueOrDefault(id, 0.0) in C#).
            fused[chunk["chunk_id"]] = fused.get(chunk["chunk_id"], 0.0) + 1 / (RRF_K + rank)
            by_id[chunk["chunk_id"]] = chunk

    # Sort the chunk ids by their total score, best first, and keep top_k.
    best = sorted(fused, key=fused.get, reverse=True)[:top_k]
    return [(fused[i], by_id[i]) for i in best]
