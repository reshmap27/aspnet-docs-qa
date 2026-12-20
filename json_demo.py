# ---------------------------------------------------------------------------------------
# json_demo.py - getting a structured (JSON) answer with quotes (Stage 1, Part E).
#
# What it does: gives Gemini one short passage about ASP.NET Core middleware, asks two
# questions, and forces the reply to be JSON in a fixed shape (answer + quotes). Then it
# checks that every quote really appears in the passage, so we can catch made-up quotes.
# The second question (capital of France) is NOT in the passage, on purpose, to see if
# the model admits it.
#
# How to run:  python json_demo.py
#
# In C# terms: like calling an API and deserializing the response into a record with
# JsonSerializer.Deserialize<CitedAnswer>(), with validation on the fields.
# ---------------------------------------------------------------------------------------

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

# Load GEMINI_API_KEY from .env, then create the Gemini client (it reads the key itself).
load_dotenv()

client = genai.Client()

# The only text the model may use to answer. """ ... """ is a multi-line string
# (like a C# raw string literal """ ... """). Upper-case name = treat it as a constant.
PASSAGE = """
In ASP.NET Core, middleware components form a pipeline. Each component can run code
before and after the next component. The order in which middleware is added in
Program.cs decides the order in which requests are processed, and the reverse order
for responses. For example, authentication should be added before authorization.
"""


# --- The shape of the answer we want back ---
# A Pydantic BaseModel is like a C# DTO / record with built-in validation.
# `quote: str` declares a property named quote of type string.
# Field(description=...) adds a note that goes into the JSON schema, so Gemini reads it
# and knows what to put in that field (a bit like a [Description] attribute).
class Citation(BaseModel):
    quote: str = Field(description="A short exact quote from the passage that supports the answer.")


# The full answer: the text, a yes/no for "was it in the passage?", and a list of quotes.
# list[Citation] is like List<Citation> in C#.
class CitedAnswer(BaseModel):
    answer: str = Field(description="The answer, using only the passage.")
    found_in_passage: bool = Field(description="False if the passage does not contain the answer.")
    citations: list[Citation]


# Ask Gemini one question about PASSAGE and get back a CitedAnswer object.
# `def` defines a function. `question: str` and `-> CitedAnswer` are type hints
# (parameter type and return type), like `CitedAnswer Ask(string question)` in C#.
def ask(question: str) -> CitedAnswer:
    # Build the prompt. Strings side by side inside ( ) are joined into one string.
    # f"..." is an f-string: {PASSAGE} and {question} are filled in, like $"..." in C#.
    prompt = (
        "Answer the question using only the passage below. "
        "If the passage does not contain the answer, set found_in_passage to false.\n\n"
        f"Passage:\n{PASSAGE}\n\nQuestion: {question}"
    )
    # response_format tells Gemini: reply with JSON that matches this schema.
    # CitedAnswer.model_json_schema() turns our class into a JSON Schema automatically.
    interaction = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=prompt,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": CitedAnswer.model_json_schema(),
        },
        timeout=30,
    )
    # Turn the JSON text into a CitedAnswer object. Throws an error if the JSON doesn't
    # match the shape (like Deserialize<T> plus validation).
    return CitedAnswer.model_validate_json(interaction.output_text)


# Squash all whitespace (spaces, new lines, tabs) into single spaces.
# text.split() breaks the text into words; " ".join(...) glues them back with one space.
# Needed because PASSAGE has line breaks, but the model's quote may not.
def normalize(text: str) -> str:
    return " ".join(text.split())


# True only if EVERY quote appears in the passage (after normalizing both).
# `all(... for c in ...)` is like LINQ: result.Citations.All(c => passage.Contains(...)).
# `x in y` on strings means "y contains x".
def citations_are_real(result: CitedAnswer) -> bool:
    passage = normalize(PASSAGE)
    return all(normalize(c.quote) in passage for c in result.citations)


# --- Run the demo (top-level code runs when you start the file) ---
# Loop over two questions: one the passage answers, one it doesn't.
# For each: print the JSON answer, then compare two quote checks:
#   "exact match"      = quote found exactly as written (can fail because of line breaks).
#   "normalized match" = quote found after squashing whitespace (the fairer check).
for question in [
    "Why does the order of middleware matter?",
    "What is the capital of France?",
]:
    result = ask(question)
    print(question)
    print(result.model_dump_json(indent=2))
    print("exact match:", all(c.quote in PASSAGE for c in result.citations))
    print("normalized match:", citations_are_real(result))
    print()
