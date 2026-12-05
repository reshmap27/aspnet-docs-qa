from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from google import genai
from google.genai._interactions_errors import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    NotFoundError,
    RateLimitError,
)
from pydantic import BaseModel, Field

load_dotenv()

client = genai.Client()
MODEL = "gemini-3.5-flash-lite"

app = FastAPI()


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class AskResponse(BaseModel):
    answer: str
    input_tokens: int
    output_tokens: int


@app.get("/")
async def root():
    return {"message": "Hello World"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    try:
        interaction = client.interactions.create(
            model=MODEL,
            input=request.question,
            timeout=30,
        )
    except (NotFoundError, AuthenticationError) as e:
        print("Gemini config error:", type(e).__name__, e)
        raise HTTPException(status_code=500, detail="Server configuration problem (model or API key).")
    except (APIConnectionError, RateLimitError) as e:
        print("Gemini temporary error:", type(e).__name__, e)
        raise HTTPException(status_code=503, detail="The AI service is busy or slow. Try again in a bit.")
    except APIError as e:
        print("Gemini API error:", type(e).__name__, e)
        raise HTTPException(status_code=502, detail="The AI service returned an error.")
    return AskResponse(
        answer=interaction.output_text,
        input_tokens=interaction.usage.total_input_tokens,
        output_tokens=interaction.usage.total_output_tokens,
    )