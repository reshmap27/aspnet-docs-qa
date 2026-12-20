# =============================================================================
# rag_demo.py - answer a question using only the doc chunks that search found
# =============================================================================
# What it does:
#   Gets the 5 best chunks from search.py, gives them to gemini-3.5-flash-lite,
#   and makes it answer ONLY from those chunks, with exact quotes as proof.
#   Then it checks that every quote really appears in its source.
#
# Project stage: Stage 2, Part D (answer with citations).
#   main.py (the web API) imports its helpers: TOP_K, CitedAnswer, build_prompt, normalize.
#   run_eval.py imports the same helpers.
#
# Where it sits in the flow ("answer a question, every time"):
#   main.py -> search -> Gemini [THIS FILE's prompt + answer shape] -> answer with page name
#
# How to run it on its own:
#   python rag_demo.py "Why does middleware order matter?"
#
# In C# terms: an AnswerService.Ask(question) method that calls SearchService,
#   builds a prompt string, calls the LLM, and deserializes JSON into a record.
#
# RAG = Retrieval-Augmented Generation: first find (retrieve) the right text,
#   then let the AI write (generate) an answer from that text only.
# =============================================================================

import sys

# Pydantic BaseModel = like a C# record with built-in validation.
# It can also produce a JSON schema, which we send to Gemini so it returns JSON in this shape.
# Field(description=...) adds a note the AI reads, like a [Description] attribute.
from pydantic import BaseModel, Field

# Reuse the Gemini client and the search() function from search.py.
from search import client, search

MODEL = "gemini-3.5-flash-lite"  # the model that writes the answer
TOP_K = 5  # how many chunks to give the model


# One piece of proof: which source number, and an exact quote from it.
# C#: public record Citation(int Source, string Quote);
class Citation(BaseModel):
    source: int = Field(description="The number of the source, for example 2 for [2].")
    quote: str = Field(description="A short exact quote from that source that supports the answer.")


# The full answer shape we ask Gemini to return as JSON.
# found_in_sources lets the model say "the docs don't cover this" instead of making things up.
# C#: public record CitedAnswer(string Answer, bool FoundInSources, List<Citation> Citations);
class CitedAnswer(BaseModel):
    answer: str = Field(description="The answer, using only the sources.")
    found_in_sources: bool = Field(description="False if the sources do not contain the answer.")
    citations: list[Citation]


# Build the text we send to Gemini: the rules, then the numbered sources, then the question.
# The "sources" line is a generator inside "\n\n".join(...): for each chunk it makes
# "[1] Title > Heading\ntext" and joins them with blank lines.
#   C#: string.Join("\n\n", chunks.Select((c, i) => $"[{i + 1}] {c.Title} > ..."))
# enumerate(chunks, start=1) gives (1, chunk1), (2, chunk2) ... so sources are numbered from 1.
# The strings in ( ... ) next to each other are glued into one long string automatically.
def build_prompt(question: str, chunks: list[dict]) -> str:
    sources = "\n\n".join(
        f"[{i}] {c['title']} > {c['heading']}\n{c['text']}" for i, c in enumerate(chunks, start=1)
    )
    return (
        "Answer the question using only the numbered sources below. "
        "Give a complete answer that covers every relevant point in the sources, explaining why as well as what. "
        "Cite the source number for every claim, with one citation for each point. "
        "Each quote must be copied exactly from its source as one continuous piece of text: "
        "keep backticks and punctuation, and never join passages with '...'. "
        "To use two separate passages, give two citations. "
        "If the sources do not contain the answer, set found_in_sources to false.\n\n"
        f"Sources:\n{sources}\n\nQuestion: {question}"
    )


# Make text easy to compare: remove backticks and squash all spaces/newlines to single spaces.
# text.split() with no argument splits on any whitespace; " ".join(...) puts it back together.
# Used to check that a quote really appears in its source.
def normalize(text: str) -> str:
    """Ignore differences in spacing and backticks, which change formatting but not meaning."""
    return " ".join(text.replace("`", "").split())


# The main RAG step: search, then ask Gemini, then turn its JSON into a CitedAnswer.
# Returns two things at once (a tuple), like C#'s (CitedAnswer, List<Chunk>) return type.
# "for _, chunk in ..." ignores the score ("_" means "I don't need this value").
# response_format asks Gemini to reply with JSON that matches the CitedAnswer schema.
# model_validate_json = JsonSerializer.Deserialize<CitedAnswer>(...) plus validation.
def ask(question: str) -> tuple[CitedAnswer, list[dict]]:
    chunks = [chunk for _, chunk in search(question, top_k=TOP_K)]
    interaction = client.interactions.create(
        model=MODEL,
        input=build_prompt(question, chunks),
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": CitedAnswer.model_json_schema(),
        },
        timeout=30,
    )
    # Tokens are the pieces of text the model reads and writes; they are what costs quota.
    print("input tokens:", interaction.usage.total_input_tokens)
    print("output tokens:", interaction.usage.total_output_tokens)
    return CitedAnswer.model_validate_json(interaction.output_text), chunks


# Runs only for "python rag_demo.py ..." (like static void Main).
# Prints the answer, then checks each citation:
#   1. Is the source number real (between 1 and the number of chunks)?
#   2. Does the quote really appear in that chunk's text? (catches made-up quotes)
# chunks[c.source - 1] because sources start at 1 but Python lists start at 0.
if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Why does middleware order matter?"
    result, chunks = ask(question)
    print()
    print("Question:", question)
    print("Found in sources:", result.found_in_sources)
    print()
    print(result.answer)
    print()
    for c in result.citations:
        # "1 <= x <= n" is a chained comparison: same as (1 <= x && x <= n) in C#.
        if not 1 <= c.source <= len(chunks):
            print(f"[{c.source}] NOT A REAL SOURCE NUMBER")
            continue
        chunk = chunks[c.source - 1]
        # "a in b" on strings = b.Contains(a) in C#.
        real = normalize(c.quote) in normalize(chunk["text"])
        print(f"[{c.source}] {chunk['url']}")
        print(f"    quote found in source: {real}")
        print(f"    \"{c.quote}\"")
