import json
import math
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


def embed_question(question: str) -> list[float]:
    response = client.models.embed_content(
        model=MODEL,
        contents=[question],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=DIMENSIONS),
    )
    return response.embeddings[0].values


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def load_chunks() -> list[dict]:
    with DATA_FILE.open() as f:
        return [json.loads(line) for line in f]


def search(question: str, top_k: int = 5) -> list[tuple[float, dict]]:
    question_vector = embed_question(question)
    scored = [(cosine(question_vector, c["embedding"]), c) for c in load_chunks()]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:top_k]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Why does middleware order matter?"
    print("Question:", question)
    print()
    for score, chunk in search(question):
        print(f"{score:.3f}  {chunk['title']} > {chunk['heading']}")
        print("       ", chunk["url"])
        print("       ", chunk["text"][:160].replace("\n", " "))
        print()