# ---------------------------------------------------------------------------------------
# stream_demo.py - a small experiment with streaming answers (Stage 1, Part E).
#
# What it does: asks Gemini to count from 1 to 15 with fun facts, but with stream=True,
# so the answer arrives in many small pieces ("events") instead of one big reply.
# Right now it prints the TYPE of every event, then the full last event, so you can see
# what the stream is made of. (The commented-out block shows how to print just the text.)
#
# How to run:  python stream_demo.py
#
# In C# terms: like reading an IAsyncEnumerable<T> with `await foreach`, where each item
# is one small update from the server.
# ---------------------------------------------------------------------------------------

from dotenv import load_dotenv
from google import genai

# Load GEMINI_API_KEY from the .env file into the environment.
load_dotenv()

# The Gemini client. It finds the API key in the environment by itself.
client = genai.Client()

# stream=True: instead of waiting for the whole answer, we get back an object we can
# loop over. Each loop step gives us one event as soon as the server sends it.
stream = client.interactions.create(
    model="gemini-3.5-flash-lite",
    input="Count from 1 to 15. Put each number on its own line with a short fun fact.",
    stream=True,
)

# The block below is switched off. It is wrapped in """ ... """, which makes it a plain
# string that Python ignores (a quick way to "comment out" many lines).
# It shows the useful version: print only the text pieces, as they arrive.
#   - "step.delta" events with delta.type "text" carry a new piece of the answer.
#   - end="" means "don't add a new line"; flush=True means "show it on screen now".
""" for event in stream:
    if event.event_type == "step.delta":
        if event.delta.type == "text":
            print(event.delta.text, end="", flush=True)
print() """


# The version that runs: print every event's type so we can see the order of events,
# and remember the last one. `None` is Python's null.
last = None
for event in stream:
    print(event.event_type)
    last = event
# The last event is "interaction.completed". It holds the finished answer and the
# token usage, so printing it shows everything the stream ended with.
print(last)
