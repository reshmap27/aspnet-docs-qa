"""Keep the chunks in Chroma, a vector database, instead of comparing against every line of a file.

Build the database once (it reuses the embeddings already in data/chunks.jsonl, so it costs no quota):
    python vector_store.py
"""

import json
from pathlib import Path

import chromadb

DB_DIR = Path("data/chroma")
COLLECTION = "aspnet_docs"
CHUNKS_FILE = Path("data/chunks.jsonl")
BATCH_SIZE = 500

_client = chromadb.PersistentClient(path=str(DB_DIR))


def build() -> None:
    """Load every chunk and its embedding into a fresh Chroma collection."""
    if COLLECTION in [c.name for c in _client.list_collections()]:
        _client.delete_collection(COLLECTION)
    # cosine = compare direction, the same measure search.py used
    collection = _client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    with CHUNKS_FILE.open() as f:
        chunks = [json.loads(line) for line in f]

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        collection.add(
            ids=[c["chunk_id"] for c in batch],
            embeddings=[c["embedding"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[{"url": c["url"], "title": c["title"], "heading": c["heading"]} for c in batch],
        )
    print(f"Stored {collection.count()} chunks in {DB_DIR}/")


def chroma_search(question_vector: list[float], top_k: int = 5) -> list[tuple[float, dict]]:
    """Ask Chroma for the chunks closest in meaning to the question."""
    collection = _client.get_collection(COLLECTION)
    result = collection.query(query_embeddings=[question_vector], n_results=top_k)
    pairs = []
    for chunk_id, text, meta, distance in zip(
        result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        chunk = {"chunk_id": chunk_id, "text": text, **meta}
        pairs.append((1 - distance, chunk))  # Chroma gives distance; 1 - distance = similarity
    return pairs


if __name__ == "__main__":
    build()
