from google import genai

from src.config import settings
from src.brain.tools import tools, get_tool_definitions

class LLM:

    def __init__(self):
        self.client = genai.Client(
            api_key=settings.llm_api_key
        )

        self.model = settings.brain.model

        self.available_tools = {
            tool.name: tool for tool in tools
        }

        self.tool_definitions = get_tool_definitions()

    def generate_response(self, prompt, system_prompt=None):

        interaction = self.client.interactions.create(
            model=self.model,
            input=prompt,
            system_instruction=system_prompt,
            tools=self.tool_definitions,
            timeout=60
        )

        for _ in range(settings.brain.max_tool_rounds):

            function_calls = [
                step for step in (interaction.steps or [])
                if step.type == "function_call"
            ]

            if not function_calls:
                break

            results = []

            for call in function_calls:
                tool = self.available_tools.get(call.name)

                try:
                    if tool is None:
                        result = "Unknown tool"
                    else:
                        result = tool.invoke(call.arguments)

                except Exception as e:
                    result = f"Tool execution failed: {str(e)}"

                results.append({
                    "type": "function_result",
                    "name": call.name,
                    "call_id": call.id,
                    "result": str(result)
                })

            # Send the results back to Gemini
            interaction = self.client.interactions.create(
                model=self.model,
                input=results,
                previous_interaction_id=interaction.id,
                timeout=60
            )

        return interaction.output_text or ""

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
