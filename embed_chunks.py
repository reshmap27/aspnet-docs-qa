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
OUT_FILE = Path("data/chunks.jsonl")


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


def main() -> None:
    chunks: list[Chunk] = []
    for doc in load_docs():
        doc_chunks, _ = chunk_doc(doc)
        chunks.extend(doc_chunks)

    OUT_FILE.parent.mkdir(exist_ok=True)
    done: set[str] = set()
    if OUT_FILE.exists():
        with OUT_FILE.open() as f:
            done = {json.loads(line)["chunk_id"] for line in f}
    todo = [c for c in chunks if c.chunk_id not in done]
    if LIMIT:
        todo = todo[:LIMIT]
    print(f"{len(chunks)} chunks, {len(done)} already embedded, {len(todo)} to do now")

    with OUT_FILE.open("a") as f:
        for start in range(0, len(todo), BATCH_SIZE):
            batch = todo[start : start + BATCH_SIZE]
            vectors = embed_batch([embedding_text(c) for c in batch])
            for chunk, vector in zip(batch, vectors):
                record = {
                    "chunk_id": chunk.chunk_id,
                    "url": chunk.url,
                    "title": chunk.title,
                    "heading": chunk.heading,
                    "text": chunk.text,
                    "embedding": vector,
                }
                f.write(json.dumps(record) + "\n")
            f.flush()
            batches_left = (len(todo) - start - len(batch) + BATCH_SIZE - 1) // BATCH_SIZE
            print(f"embedded {start + len(batch)} of {len(todo)} (about {batches_left * PAUSE_SECONDS // 60} min left)")
            if batches_left:
                time.sleep(PAUSE_SECONDS)


if __name__ == "__main__":
    main()