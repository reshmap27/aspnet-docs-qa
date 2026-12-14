import hashlib
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from chunk_docs import Chunk, chunk_doc
from load_docs import load_docs

load_dotenv()

client = genai.Client()

MODEL = "gemini-embedding-001"
DIMENSIONS = 768
BATCH_SIZE = 50
PAUSE_SECONDS = 31  # the free tier allows 100 chunks per minute, so 2 batches per minute
LIMIT = int(os.environ.get("EMBED_LIMIT", "0"))  # 0 means no limit
CACHE_FILE = Path("data/embedding_cache.jsonl")  # one line per distinct text: its fingerprint and numbers
OUT_FILE = Path("data/chunks.jsonl")  # the current chunks, each with its numbers


def is_temporary(e: BaseException) -> bool:
    code = getattr(e, "code", 0) or 0
    return isinstance(e, errors.APIError) and (code == 429 or code >= 500)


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
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT", output_dimensionality=DIMENSIONS),
    )
    return [e.values for e in response.embeddings]


def embedding_text(chunk: Chunk) -> str:
    return f"{chunk.title}\n{chunk.heading}\n\n{chunk.text}"


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_cache() -> dict[str, list[float]]:
    cache: dict[str, list[float]] = {}
    CACHE_FILE.parent.mkdir(exist_ok=True)
    if CACHE_FILE.exists():
        with CACHE_FILE.open() as f:
            for line in f:
                record = json.loads(line)
                cache[record["hash"]] = record["embedding"]
    elif OUT_FILE.exists():  # first run after this change: seed the cache from the old file
        with OUT_FILE.open() as f, CACHE_FILE.open("w") as out:
            for line in f:
                r = json.loads(line)
                h = text_hash(f"{r['title']}\n{r['heading']}\n\n{r['text']}")
                cache[h] = r["embedding"]
                out.write(json.dumps({"hash": h, "embedding": r["embedding"]}) + "\n")
    return cache


def write_chunks(chunks: list[Chunk], cache: dict[str, list[float]]) -> None:
    tmp = OUT_FILE.with_suffix(".tmp")
    with tmp.open("w") as f:
        for chunk in chunks:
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


def main() -> None:
    chunks: list[Chunk] = []
    for doc in load_docs():
        doc_chunks, _ = chunk_doc(doc)
        chunks.extend(doc_chunks)

    cache = load_cache()
    needed: dict[str, str] = {}
    for chunk in chunks:
        text = embedding_text(chunk)
        h = text_hash(text)
        if h not in cache and h not in needed:
            needed[h] = text
    todo = list(needed.items())
    if LIMIT:
        todo = todo[:LIMIT]
    print(f"{len(chunks)} chunks, {len(cache)} embeddings in the cache, {len(needed)} new or changed texts (doing {len(todo)} now)")

    with CACHE_FILE.open("a") as f:
        for start in range(0, len(todo), BATCH_SIZE):
            batch = todo[start : start + BATCH_SIZE]
            vectors = embed_batch([text for _, text in batch])
            for (h, _), vector in zip(batch, vectors):
                cache[h] = vector
                f.write(json.dumps({"hash": h, "embedding": vector}) + "\n")
            f.flush()
            batches_left = (len(todo) - start - len(batch) + BATCH_SIZE - 1) // BATCH_SIZE
            print(f"embedded {start + len(batch)} of {len(todo)} (about {batches_left * PAUSE_SECONDS // 60} min left)")
            if batches_left:
                time.sleep(PAUSE_SECONDS)

    if all(text_hash(embedding_text(c)) in cache for c in chunks):
        write_chunks(chunks, cache)
        print(f"wrote {len(chunks)} chunks to {OUT_FILE}")
    else:
        print("not finished: run the same command again to continue")


if __name__ == "__main__":
    main()