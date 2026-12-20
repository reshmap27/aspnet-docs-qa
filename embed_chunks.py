# =================================================================================================
# embed_chunks.py - turn every chunk into an embedding and save them all to data/chunks.jsonl.
#
# What it does: loads and chunks the docs (load_docs.py + chunk_docs.py), sends each chunk's text
# to Gemini to get its embedding (768 numbers that capture its meaning), and writes every chunk
# with its numbers to data/chunks.jsonl.
# A cache (data/embedding_cache.jsonl) remembers embeddings already made, so a re-run only pays
# for new or changed chunks. If the run stops halfway, just run it again: it continues.
#
# Project stage: Stage 2, Part B "embeddings" (turn each chunk into 768 numbers that capture its
# meaning, using gemini-embedding-001, with a cache). embed_test.py was the small experiment;
# this file does it for all 1,854 chunks.
#
# Where it sits in the flow ("get the book ready", done once):
#     load_docs.py  ->  chunk_docs.py  ->  embed_chunks.py  ->  Chroma (vector_store.py)
#
# How to run it (needs your Gemini API key in .env; on the free tier the first full run takes
# around 20 minutes because of the pause between batches):
#     python embed_chunks.py
# To do only a few new texts as a test:  EMBED_LIMIT=100 python embed_chunks.py
#
# In C# terms: a console app that calls a web API in batches, with a Polly retry policy, and
# a Dictionary<string, float[]> cache saved to a file.
#
# What is ".jsonl"? "JSON Lines": a text file with one JSON object per line. Easy to append to,
# and easy to read one line at a time.
# =================================================================================================

import hashlib  # SHA-256 fingerprints of text
import json  # JSON read/write, like System.Text.Json
import os
import time  # time.sleep = Thread.Sleep (in seconds)
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
# tenacity = a retry library, like Polly in .NET
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from chunk_docs import Chunk, chunk_doc
from load_docs import load_docs

load_dotenv()  # loads the API key (and EMBED_LIMIT if set) from .env

client = genai.Client()  # the Gemini client; it finds the API key in the environment

MODEL = "gemini-embedding-001"
DIMENSIONS = 768  # numbers per embedding
BATCH_SIZE = 50  # chunks sent to Gemini in one call
PAUSE_SECONDS = 31  # the free tier allows 100 chunks per minute, so 2 batches per minute
LIMIT = int(os.environ.get("EMBED_LIMIT", "0"))  # 0 means no limit
CACHE_FILE = Path("data/embedding_cache.jsonl")  # one line per distinct text: its fingerprint and numbers
OUT_FILE = Path("data/chunks.jsonl")  # the current chunks, each with its numbers


# Decides whether an error is worth retrying: 429 (too many requests / quota) or any 5xx
# (server busy, e.g. Gemini 503). Other errors (e.g. a bad API key) fail right away.
# getattr(e, "code", 0) reads e.code, or 0 if the error has no "code" (safe property access).
def is_temporary(e: BaseException) -> bool:
    code = getattr(e, "code", 0) or 0
    return isinstance(e, errors.APIError) and (code == 429 or code >= 500)


# Sends one batch of texts to Gemini and returns one embedding per text.
# The @retry line above the function is a "decorator": it wraps the function with extra
# behaviour, like an attribute + Polly policy in C#. Here: if a temporary error happens, wait
# (10s, then longer, up to 60s, with a little randomness) and try again, at most 6 times.
# reraise=True: if all 6 tries fail, throw the original error.
@retry(
    retry=retry_if_exception(is_temporary),
    stop=stop_after_attempt(6),
    wait=wait_exponential_jitter(initial=10, max=60),
    reraise=True,
)
def embed_batch(texts: list[str]) -> list[list[float]]:
    response = client.models.embed_content(
        model=MODEL,
        contents=texts,
        # RETRIEVAL_DOCUMENT = "these are passages that will be searched"
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT", output_dimensionality=DIMENSIONS),
    )
    return [e.values for e in response.embeddings]


# The text we actually embed for a chunk: page title + heading path + the chunk text.
# Adding the title and heading gives the model context (e.g. which page this paragraph is from).
def embedding_text(chunk: Chunk) -> str:
    return f"{chunk.title}\n{chunk.heading}\n\n{chunk.text}"


# A fingerprint of a text: a SHA-256 hash as a 64-character hex string. Same text -> same hash,
# any change -> different hash. Used as the cache key, so we can tell if a chunk's text changed.
def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Reads the cache file into a dictionary: {hash: embedding}. Like Dictionary<string, float[]>.
# "with X.open() as f:" opens a file and closes it automatically at the end of the block,
# like C#'s  using (var f = File.OpenText(...)) { ... }.
# "for line in f" reads the file one line at a time; json.loads turns one line into a dict.
def load_cache() -> dict[str, list[float]]:
    cache: dict[str, list[float]] = {}
    CACHE_FILE.parent.mkdir(exist_ok=True)  # make sure the data/ folder exists
    if CACHE_FILE.exists():
        with CACHE_FILE.open() as f:
            for line in f:
                record = json.loads(line)
                cache[record["hash"]] = record["embedding"]
    # One-time upgrade path: before the cache existed, embeddings lived only in chunks.jsonl.
    # So if there is no cache yet but there is an old chunks.jsonl, build the cache from it
    # (no need to pay Gemini again for those).
    elif OUT_FILE.exists():  # first run after this change: seed the cache from the old file
        with OUT_FILE.open() as f, CACHE_FILE.open("w") as out:  # two files open at once
            for line in f:
                r = json.loads(line)
                h = text_hash(f"{r['title']}\n{r['heading']}\n\n{r['text']}")
                cache[h] = r["embedding"]
                out.write(json.dumps({"hash": h, "embedding": r["embedding"]}) + "\n")
    return cache


# Writes the final output file: one JSON line per chunk with its text, page info and embedding.
# It writes to a temporary file first and then replaces the real file in one step, so a crash
# halfway never leaves a half-written chunks.jsonl (like File.Replace in C#).
def write_chunks(chunks: list[Chunk], cache: dict[str, list[float]]) -> None:
    tmp = OUT_FILE.with_suffix(".tmp")  # data/chunks.tmp
    with tmp.open("w") as f:
        for chunk in chunks:
            # A dict literal - becomes one JSON object, like an anonymous object in C#.
            record = {
                "chunk_id": chunk.chunk_id,
                "url": chunk.url,
                "title": chunk.title,
                "heading": chunk.heading,
                "text": chunk.text,
                "embedding": cache[text_hash(embedding_text(chunk))],
            }
            f.write(json.dumps(record) + "\n")
    tmp.replace(OUT_FILE)


# The whole job, step by step:
#   1. Load and chunk all docs pages.
#   2. Load the cache and find which chunk texts are not in it yet ("needed").
#   3. Send those to Gemini in batches of 50, pausing 31s between batches (free-tier limit).
#      Each new embedding is appended to the cache file right away, so nothing is lost if it stops.
#   4. If every chunk now has an embedding, write data/chunks.jsonl.
def main() -> None:
    # Step 1. In "doc_chunks, _ = ...", the "_" means "I don't need this second value"
    # (the dropped count).
    chunks: list[Chunk] = []
    for doc in load_docs():
        doc_chunks, _ = chunk_doc(doc)
        chunks.extend(doc_chunks)

    # Step 2. "needed" is a dict {hash: text}, so the same text appearing twice is embedded once.
    cache = load_cache()
    needed: dict[str, str] = {}
    for chunk in chunks:
        text = embedding_text(chunk)
        h = text_hash(text)
        if h not in cache and h not in needed:
            needed[h] = text
    todo = list(needed.items())  # a list of (hash, text) pairs
    if LIMIT:
        todo = todo[:LIMIT]  # only the first LIMIT items (for test runs)
    print(f"{len(chunks)} chunks, {len(cache)} embeddings in the cache, {len(needed)} new or changed texts (doing {len(todo)} now)")

    # Step 3. Open the cache file in "a" (append) mode, so new lines are added at the end.
    with CACHE_FILE.open("a") as f:
        # range(0, n, 50) = 0, 50, 100, ... - the start of each batch
        for start in range(0, len(todo), BATCH_SIZE):
            batch = todo[start : start + BATCH_SIZE]  # slicing: items start..start+49
            vectors = embed_batch([text for _, text in batch])
            # zip pairs each (hash, text) with its vector; "(h, _)" unpacks the pair, ignoring text
            for (h, _), vector in zip(batch, vectors):
                cache[h] = vector
                f.write(json.dumps({"hash": h, "embedding": vector}) + "\n")
            f.flush()  # force the lines to disk now, not later
            # How many batches remain (rounded up), used for the time estimate and the pause.
            batches_left = (len(todo) - start - len(batch) + BATCH_SIZE - 1) // BATCH_SIZE
            print(f"embedded {start + len(batch)} of {len(todo)} (about {batches_left * PAUSE_SECONDS // 60} min left)")
            if batches_left:
                time.sleep(PAUSE_SECONDS)

    # Step 4. all(...) = LINQ All(): true only if every chunk has its embedding in the cache.
    if all(text_hash(embedding_text(c)) in cache for c in chunks):
        write_chunks(chunks, cache)
        print(f"wrote {len(chunks)} chunks to {OUT_FILE}")
    else:
        print("not finished: run the same command again to continue")


# Runs main() only for "python embed_chunks.py", not when another file imports this one.
if __name__ == "__main__":
    main()
