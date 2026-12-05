from dotenv import load_dotenv
from google import genai
from google.genai._interactions_errors import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    NotFoundError,
    RateLimitError,
)

load_dotenv()  # reads GEMINI_API_KEY from your .env file

client = genai.Client()  # picks the key up from the environment

MODEL = "gemini-3.5-flash-lite"

try:
    interaction = client.interactions.create(
        model=MODEL,
        input="Explain what a REST API is in two sentences.",
        timeout=30,
    )
except NotFoundError as e:
    print("Model name not found. Check MODEL. Details:", e)
except AuthenticationError:
    print("Key rejected. Check GEMINI_API_KEY in .env.")
except (APIConnectionError, RateLimitError):
    print("Temporary problem (timeout, connection or rate limit). Try again in a bit.")
except APIError as e:
    print("Other API error:", type(e).__name__, e)
else:
    print(interaction.output_text)
    print("input tokens:", interaction.usage.total_input_tokens)
    print("output tokens:", interaction.usage.total_output_tokens)