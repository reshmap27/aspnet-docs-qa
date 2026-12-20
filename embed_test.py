# =================================================================================================
# embed_test.py - a small experiment to see what an "embedding" is and why it is useful.
#
# What it does: turns 3 short sentences and 1 question into embeddings, then scores how close
# each sentence is to the question. The middleware sentence should score highest.
#
# What is an embedding? A list of numbers (here 768 of them) that captures the MEANING of a text.
# Texts with similar meaning get similar numbers, even if they use different words. This list of
# numbers is also called a "vector". To compare two vectors we use "cosine similarity": about 1.0
# means "same meaning", lower means less related.
#
# Project stage: Stage 2, Part B "embeddings" (turn each chunk into 768 numbers that capture its
# meaning, using gemini-embedding-001, with a cache). This file is the try-it-out version;
# embed_chunks.py does it for real for all 1,854 chunks.
#
# Where it sits in the flow ("get the book ready", done once):
#     load_docs.py  ->  chunk_docs.py  ->  embed_chunks.py  ->  Chroma (vector_store.py)
# This file is a side experiment, not part of that chain.
#
# How to run it (needs your Gemini API key in .env; uses a tiny bit of free quota):
#     python embed_test.py
#
# In C# terms: a small console app (top-level statements) that calls a web API and
# compares two double[] arrays.
# =================================================================================================

import math

from dotenv import load_dotenv
from google import genai  # Google's Gemini SDK
from google.genai import types

load_dotenv()  # loads the API key from .env into environment variables

# The Gemini client. It finds the API key in the environment by itself (like an HttpClient that
# is already configured).
client = genai.Client()

MODEL = "gemini-embedding-001"  # Google's embedding model
DIMENSIONS = 768  # how many numbers we want per text (the model can give more; 768 is enough)


# Sends a list of texts to Gemini and gets back one vector (list of 768 floats) per text.
# task_type tells the model how the text will be used:
#   "RETRIEVAL_DOCUMENT" = a passage that will be searched,
#   "RETRIEVAL_QUERY"    = a question that searches.
# The model tunes the numbers slightly for each role, which makes matching better.
# "list[list[float]]" = a list of vectors, like List<float[]> in C#.
def embed(texts: list[str], task_type: str) -> list[list[float]]:
    response = client.models.embed_content(
        model=MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=DIMENSIONS),
    )
    # List comprehension: like response.Embeddings.Select(e => e.Values).ToList()
    return [e.values for e in response.embeddings]


# Cosine similarity: how much two vectors point in the same direction (1.0 = same meaning).
# Formula: (a . b) / (length of a * length of b).
# zip(a, b) pairs up items from two lists, like a.Zip(b) in LINQ.
def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


# The test data: 3 passages (only the first one answers the question) and 1 question.
passages = [
    "The order in which middleware is added in Program.cs decides the order in which requests are processed.",
    "Dependency injection lets you register services in the service container and inject them into constructors.",
    "Logging providers write log messages to the console, the debugger, or other destinations.",
]
question = "Why does middleware order matter?"

# Turn the passages and the question into vectors. [0] takes the first (and only) question vector.
passage_vectors = embed(passages, "RETRIEVAL_DOCUMENT")
question_vector = embed([question], "RETRIEVAL_QUERY")[0]

# Show what a vector looks like, then the score of each passage against the question.
# The middleware passage should get the highest score.
print("vector length:", len(question_vector))
print("first 5 numbers:", [round(x, 4) for x in question_vector[:5]])
print()
for passage, vector in zip(passages, passage_vectors):
    print(round(cosine(question_vector, vector), 3), passage[:70])
