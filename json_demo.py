from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

load_dotenv()

client = genai.Client()

PASSAGE = """
In ASP.NET Core, middleware components form a pipeline. Each component can run code
before and after the next component. The order in which middleware is added in
Program.cs decides the order in which requests are processed, and the reverse order
for responses. For example, authentication should be added before authorization.
"""


class Citation(BaseModel):
    quote: str = Field(description="A short exact quote from the passage that supports the answer.")


class CitedAnswer(BaseModel):
    answer: str = Field(description="The answer, using only the passage.")
    found_in_passage: bool = Field(description="False if the passage does not contain the answer.")
    citations: list[Citation]


def ask(question: str) -> CitedAnswer:
    prompt = (
        "Answer the question using only the passage below. "
        "If the passage does not contain the answer, set found_in_passage to false.\n\n"
        f"Passage:\n{PASSAGE}\n\nQuestion: {question}"
    )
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
    return CitedAnswer.model_validate_json(interaction.output_text)


def normalize(text: str) -> str:
    return " ".join(text.split())


def citations_are_real(result: CitedAnswer) -> bool:
    passage = normalize(PASSAGE)
    return all(normalize(c.quote) in passage for c in result.citations)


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