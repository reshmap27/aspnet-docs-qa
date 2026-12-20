# =================================================================================================
# vector_store.py - store all chunks and their embeddings in Chroma, a vector database.
#
# What it does: build() copies every chunk (text + page info + its 768 numbers) from
# data/chunks.jsonl into a Chroma database saved in data/chroma/. chroma_search() then asks
# Chroma for the chunks whose numbers are closest to a question's numbers.
# Why: before this, search.py compared the question against every chunk in the file, one by one.
# Chroma keeps a smart index (called HNSW) that finds the closest ones without checking all of
# them. Same results, about 93x faster per search.
#
# Project stage: Stage 2, Part E (store the chunks in the Chroma database: same results,
# 93x faster search).
#
# Where it sits in the flow ("get the book ready", done once):
#     load_docs.py  ->  chunk_docs.py  ->  embed_chunks.py  ->  Chroma (this file)
# After that, the search code calls chroma_search() for every question.
#
# How to run it (build the database once; it costs no Gemini quota):
#     python vector_store.py
# Other files use it with:  from vector_store import chroma_search
#
# In C# terms: a small repository class over an embedded database (think SQLite), with a
# Build() method and a Search(float[] vector, int topK) method.
# =================================================================================================
"""Keep the chunks in Chroma, a vector database, instead of comparing against every line of a file.

Build the database once (it reuses the embeddings already in data/chunks.jsonl, so it costs no quota):
    python vector_store.py
"""

import json
from pathlib import Path

import chromadb

DB_DIR = Path("data/chroma")  # where Chroma saves its files on disk
COLLECTION = "aspnet_docs"  # a "collection" is like a table in a normal database
CHUNKS_FILE = Path("data/chunks.jsonl")  # made by embed_chunks.py
BATCH_SIZE = 500  # how many chunks to add to Chroma in one call

# One Chroma client for the whole file. PersistentClient = the data is saved to disk (DB_DIR),
# so it is still there next time. The leading "_" in "_client" is a Python convention for
# "private to this file" (Python has no "private" keyword).
_client = chromadb.PersistentClient(path=str(DB_DIR))


# Builds the database from scratch: delete the old collection if it exists, create a new empty
# one, then add all chunks in batches of 500. Safe to run again: you always get a fresh copy.
def build() -> None:
    """Load every chunk and its embedding into a fresh Chroma collection."""
    # [c.name for c in ...] = a list of the names of all existing collections (list comprehension)
    if COLLECTION in [c.name for c in _client.list_collections()]:
        _client.delete_collection(COLLECTION)
    # cosine = compare direction, the same measure search.py used
    collection = _client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    # Read the whole file: one dict per line. "with" closes the file afterwards (like "using").
    with CHUNKS_FILE.open() as f:
        chunks = [json.loads(line) for line in f]

    # For each batch, give Chroma four lists in the same order: ids, embeddings (the numbers),
    # documents (the text), and metadatas (extra info we want back with each result).
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]  # slicing: the next 500 chunks
        collection.add(
            ids=[c["chunk_id"] for c in batch],
            embeddings=[c["embedding"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[{"url": c["url"], "title": c["title"], "heading": c["heading"]} for c in batch],
        )
    print(f"Stored {collection.count()} chunks in {DB_DIR}/")


# Search: give it a question's embedding (768 numbers) and get back the top_k closest chunks,
# best first, as a list of (similarity score, chunk dict) pairs.
# Chroma's result has lists-inside-lists because it can answer many questions at once; we sent
# one question, so [0] takes the answers for that one question.
def chroma_search(question_vector: list[float], top_k: int = 5) -> list[tuple[float, dict]]:
    """Ask Chroma for the chunks closest in meaning to the question."""
    collection = _client.get_collection(COLLECTION)
    result = collection.query(query_embeddings=[question_vector], n_results=top_k)
    pairs = []
    # zip walks the four lists side by side, one result at a time.
    for chunk_id, text, meta, distance in zip(
        result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        # {**meta} copies all key/values from meta into this new dict (like a spread operator),
        # so the chunk has chunk_id, text, url, title and heading.
        chunk = {"chunk_id": chunk_id, "text": text, **meta}
        pairs.append((1 - distance, chunk))  # Chroma gives distance; 1 - distance = similarity
    return pairs


# Runs only for "python vector_store.py" (not when imported): build the database.
if __name__ == "__main__":
    build()
