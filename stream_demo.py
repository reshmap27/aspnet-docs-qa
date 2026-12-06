from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client()

stream = client.interactions.create(
    model="gemini-3.5-flash-lite",
    input="Count from 1 to 15. Put each number on its own line with a short fun fact.",
    stream=True,
)

""" for event in stream:
    if event.event_type == "step.delta":
        if event.delta.type == "text":
            print(event.delta.text, end="", flush=True)
print() """


last = None
for event in stream:
    print(event.event_type)
    last = event
print(last)