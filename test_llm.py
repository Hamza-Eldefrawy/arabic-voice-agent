import time
import importlib.metadata

from src.config import settings
from src.brain.llm import LLM

print("Gemini model:", settings.brain.model, flush=True)
print("API key loaded:", bool(settings.llm_api_key), flush=True)
print("Google GenAI SDK:", importlib.metadata.version("google-genai"), flush=True)

llm = LLM()

print("Sending request...", flush=True)
start = time.perf_counter()

try:
    response = llm.generate_response("Say hello in Arabic")

    print(f"Completed in {time.perf_counter() - start:.2f} seconds")
    print("Response:", response)

except Exception as e:
    print(f"Error after {time.perf_counter() - start:.2f} seconds")
    print(f"{type(e).__name__}: {e}")