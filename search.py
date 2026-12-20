# =============================================================================
# search.py - find the doc chunks that best match a question
# =============================================================================
# What it does:
#   Turns your question into a list of numbers (an "embedding") with Gemini's
#   gemini-embedding-001 model, then finds the 5 doc chunks whose numbers are
#   closest. "Closest numbers" means "closest meaning".
#
# Project stage: Stage 2, Part C (search). Later parts plug in here too:
#   "chroma" (vector_store.py), "hybrid" (hybrid.py) and "rerank" (rerank.py).
#
# Where it sits in the flow ("answer a question, every time"):
#   main.py -> search()  [THIS FILE] -> Gemini writes the answer -> answer with page name
#
# How to run it on its own (prints the top 5 chunks, no answer):
#   python search.py "Why does middleware order matter?"
#   SEARCH_MODE=hybrid python search.py "What is IHttpClientFactory?"
#
# In C# terms: a static SearchService class with a Search(question) method that
#   returns the top 5 (score, chunk) pairs, plus a small in-memory cache.
# =============================================================================

# --- Imports ("using" statements in C#) ---
# hashlib: makes a short fingerprint (hash) of text, used as a cache key.
# json: read/write JSON (like System.Text.Json).
# math: square roots for the cosine formula.
# os: read environment variables (like Environment.GetEnvironmentVariable).
# sys: read command-line arguments (like string[] args in Main).
# Path: a file path object (like FileInfo / Path in .NET).
import hashlib
import json
import math
import os
import sys
from pathlib import Path

# dotenv: loads the API key from the .env file into environment variables.
# genai: Google's Gemini SDK (like a NuGet client library for the Gemini API).
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Read .env so the Gemini client can find its API key.
load_dotenv()

# One shared Gemini client for the whole program. Other files import it from here
# (rag_demo.py, rerank.py, run_eval.py), like a singleton registered in DI.
client = genai.Client()

# --- Settings (like const fields in C#; UPPER_CASE is the Python convention) ---
MODEL = "gemini-embedding-001"  # the model that turns text into numbers
DIMENSIONS = 768  # how many numbers each embedding has
DATA_FILE = Path("data/chunks.jsonl")  # every doc chunk + its embedding, one JSON per line
QUERY_CACHE_FILE = Path("data/query_cache.jsonl")  # saved question embeddings

# Which search to use: "vector" (plain file), "chroma", "hybrid" or "rerank".
# os.getenv("SEARCH_MODE", "vector") = read the env variable, or use "vector" if it is not set.
SEARCH_MODE = os.getenv("SEARCH_MODE", "vector")


# Load the saved question embeddings from disk into a dictionary.
# Returns dict[str, list[float]] = Dictionary<string, List<float>> in C#.
# The leading "_" means "private to this file" (a naming convention, not enforced).
# The last line is a "dict comprehension": it builds a dictionary in one line.
#   map(json.loads, f) turns each line of the file into a Python dict.
#   C# version: rows.ToDictionary(r => r["hash"], r => r["embedding"])
def _load_query_cache() -> dict[str, list[float]]:
    if not QUERY_CACHE_FILE.exists():
        return {}
    # "with ... as f" opens the file and closes it at the end, like C#'s "using".
    with QUERY_CACHE_FILE.open() as f:
        return {row["hash"]: row["embedding"] for row in map(json.loads, f)}


# Runs once, when this file is first imported (like a static constructor).
_query_cache = _load_query_cache()


# Turn a question into 768 numbers. Checks the cache first, so the same question
# never costs Gemini quota twice. New results are added to memory and to the file.
def embed_question(question: str) -> list[float]:
    """Embed a question, reusing saved numbers so the same question never costs quota twice."""
    # The cache key is a SHA-256 hash of the question text (a fixed-length fingerprint).
    key = hashlib.sha256(question.encode("utf-8")).hexdigest()
    if key in _query_cache:
        return _query_cache[key]
    # Ask Gemini for the embedding. task_type="RETRIEVAL_QUERY" tells it this is a
    # question to search with (the doc chunks were embedded as documents).
    response = client.models.embed_content(
        model=MODEL,
        contents=[question],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=DIMENSIONS),
    )
    vector = response.embeddings[0].values
    _query_cache[key] = vector
    # Append one JSON line to the cache file ("a" = append mode).
    QUERY_CACHE_FILE.parent.mkdir(exist_ok=True)
    with QUERY_CACHE_FILE.open("a") as f:
        f.write(json.dumps({"hash": key, "embedding": vector}) + "\n")
    return vector


# Cosine similarity: how much two lists of numbers "point the same way".
# 1.0 = same meaning, 0 = unrelated. In plain words: multiply the matching
# numbers and add them up (the "dot product"), then divide by the two lengths.
# zip(a, b) pairs up items: (a[0], b[0]), (a[1], b[1]) ... like LINQ's Zip.
# sum(x * y for ...) is a "generator expression": like a.Zip(b, (x, y) => x * y).Sum().
def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


# All chunks, kept in memory after the first load. "list[dict] | None" means
# "a list of dicts, or null" (like List<Dictionary<...>>? in C#).
_chunks: list[dict] | None = None


# Load every chunk from data/chunks.jsonl the first time, then reuse it (lazy loading).
# "global _chunks" lets this function change the file-level variable above
# (like assigning a static field). The list comprehension reads one dict per line:
#   C#: File.ReadLines(path).Select(JsonParse).ToList()
def load_chunks() -> list[dict]:
    """Read the pantry once and keep it in memory."""
    global _chunks
    if _chunks is None:
        with DATA_FILE.open() as f:
            _chunks = [json.loads(line) for line in f]
    return _chunks


# Mode "vector": the simplest search. Score every chunk against the question
# with cosine(), sort best first, keep the top_k.
# Returns a list of (score, chunk) tuples, like List<(float Score, Chunk Chunk)> in C#.
# sort(key=lambda pair: pair[0], reverse=True) = OrderByDescending(p => p.Score).
# scored[:top_k] is "slicing": the first top_k items, like .Take(top_k).
def vector_search(question: str, top_k: int = 5) -> list[tuple[float, dict]]:
    """Meaning search over the plain file: compare the question with every chunk."""
    question_vector = embed_question(question)
    scored = [(cosine(question_vector, c["embedding"]), c) for c in load_chunks()]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:top_k]


# The one entry point everyone calls (main.py, rag_demo.py, run_eval.py).
# It picks the search method by mode, like a switch statement over a strategy.
# "mode or SEARCH_MODE" = use mode if given, else the env setting (like mode ?? SEARCH_MODE).
# The imports inside each branch load those files only when that mode is used.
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


# This block runs only when you start this file directly ("python search.py"),
# not when another file imports it. It is like static void Main(string[] args).
# sys.argv[1:] = the command-line words after the file name, joined into one question.
# f"{score:.3f}" is an f-string (like C#'s $"{score:F3}"): score with 3 decimals.
if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Why does middleware order matter?"
    print("Question:", question, f"(mode: {SEARCH_MODE})")
    print()
    for score, chunk in search(question):
        print(f"{score:.3f}  {chunk['title']} > {chunk['heading']}")
        print("       ", chunk["url"])
        # Show only the first 160 characters, on one line.
        print("       ", chunk["text"][:160].replace("\n", " "))
        print()
