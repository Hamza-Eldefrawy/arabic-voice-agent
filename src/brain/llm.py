from google import genai
from src.config import settings

class LLM:

    def __init__(self):
        self.client = genai.Client(
            api_key=settings.llm_api_key
        )

        self.model = settings.brain.model

    
    def generate_response(self, prompt, system_prompt=None):

        response = self.client.interactions.create(
            model=self.model,
            input=prompt,
            system_instruction=system_prompt,
            timeout=60
        )

        return response.output_text or ""


    def stream_response(self, prompt, system_prompt=None):

        response = self.client.interactions.create(
            model=self.model,
            input=prompt,
            system_instruction=system_prompt,
            stream=True
        )

        for event in response:
            if event.type == "content_delta":
                if event.delta.type == "text":
                    yield event.delta.text
