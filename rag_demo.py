import sys

from pydantic import BaseModel, Field

from search import client, search

MODEL = "gemini-3.5-flash-lite"
TOP_K = 5


class Citation(BaseModel):
    source: int = Field(description="The number of the source, for example 2 for [2].")
    quote: str = Field(description="A short exact quote from that source that supports the answer.")


class CitedAnswer(BaseModel):
    answer: str = Field(description="The answer, using only the sources.")
    found_in_sources: bool = Field(description="False if the sources do not contain the answer.")
    citations: list[Citation]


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


def normalize(text: str) -> str:
    """Ignore differences in spacing and backticks, which change formatting but not meaning."""
    return " ".join(text.replace("`", "").split())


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
    print("input tokens:", interaction.usage.total_input_tokens)
    print("output tokens:", interaction.usage.total_output_tokens)
    return CitedAnswer.model_validate_json(interaction.output_text), chunks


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
        if not 1 <= c.source <= len(chunks):
            print(f"[{c.source}] NOT A REAL SOURCE NUMBER")
            continue
        chunk = chunks[c.source - 1]
        real = normalize(c.quote) in normalize(chunk["text"])
        print(f"[{c.source}] {chunk['url']}")
        print(f"    quote found in source: {real}")
        print(f"    \"{c.quote}\"")
