# ---------------------------------------------------------------------------------------
# hello_llm.py - your very first call to an AI model (Stage 1, Part C).
#
# What it does: sends one fixed question to Gemini ("Explain what a REST API is...")
# and prints the answer plus how many tokens it used. If something goes wrong, it
# prints a friendly message that says what kind of problem it was.
#
# How to run:  python hello_llm.py
#
# In C# terms: a tiny console app (Program.cs with top-level statements) that makes
# one HttpClient call inside a try/catch.
# ---------------------------------------------------------------------------------------

# --- Imports (like `using` lines in C#) ---
# dotenv  = reads a .env file into environment variables.
# genai   = Google's Gemini library (the SDK we use to talk to the model).
# The error classes below are the different exceptions Gemini can throw, so we can
# catch each kind separately (like catching HttpRequestException vs TimeoutException).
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

# The model that writes answers. A plain module-level variable, used like a const.
MODEL = "gemini-3.5-flash-lite"

# --- Make the call ---
# Python has no "Program.Main": code at the top level of the file just runs, top to bottom.
# try / except / else works like C# try / catch, plus one extra part:
#   - each `except X` is a `catch (X e)` block.
#   - `except (A, B)` catches either type (like `catch (Exception e) when (e is A or B)`).
#   - `else` runs ONLY if no exception happened. We print the answer there.
try:
    # Send the question to Gemini. timeout=30 means give up after 30 seconds.
    interaction = client.interactions.create(
        model=MODEL,
        input="Explain what a REST API is in two sentences.",
        timeout=30,
    )
# Wrong model name (the server said 404 Not Found).
except NotFoundError as e:
    print("Model name not found. Check MODEL. Details:", e)
# Bad or missing API key (401/403).
except AuthenticationError:
    print("Key rejected. Check GEMINI_API_KEY in .env.")
# Problems that usually fix themselves if you wait: network trouble or too many requests.
except (APIConnectionError, RateLimitError):
    print("Temporary problem (timeout, connection or rate limit). Try again in a bit.")
# Any other Gemini error. APIError is the base class of all the ones above, so it goes
# last (same rule as C#: catch the most specific exceptions first).
except APIError as e:
    print("Other API error:", type(e).__name__, e)
else:
    # Success: print the answer text and the token counts (tokens = what you pay for).
    print(interaction.output_text)
    print("input tokens:", interaction.usage.total_input_tokens)
    print("output tokens:", interaction.usage.total_output_tokens)
