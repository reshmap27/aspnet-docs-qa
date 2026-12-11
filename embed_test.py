import math

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client()

MODEL = "gemini-embedding-001"
DIMENSIONS = 768


def embed(texts: list[str], task_type: str) -> list[list[float]]:
    response = client.models.embed_content(
        model=MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=DIMENSIONS),
    )
    return [e.values for e in response.embeddings]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


passages = [
    "The order in which middleware is added in Program.cs decides the order in which requests are processed.",
    "Dependency injection lets you register services in the service container and inject them into constructors.",
    "Logging providers write log messages to the console, the debugger, or other destinations.",
]
question = "Why does middleware order matter?"

passage_vectors = embed(passages, "RETRIEVAL_DOCUMENT")
question_vector = embed([question], "RETRIEVAL_QUERY")[0]

print("vector length:", len(question_vector))
print("first 5 numbers:", [round(x, 4) for x in question_vector[:5]])
print()
for passage, vector in zip(passages, passage_vectors):
    print(round(cosine(question_vector, vector), 3), passage[:70])