from src.brain.prompt_builder import PromptBuilder

class Brain:

    def __init__(self, llm, memory, system_prompt_path):

        self.llm = llm
        self.memory = memory

        self.prompt_builder = PromptBuilder(
            memory,
            system_prompt_path
        )

    def respond(self, conversation_id, user_message):

        system_prompt, prompt = self.prompt_builder.build(
            conversation_id,
            user_message
        )

        self.memory.save_user_message(
            conversation_id,
            user_message
        )

        response_parts = []

        for chunk in self.llm.stream_response(
            prompt,
            system_prompt=system_prompt
        ):
            response_parts.append(chunk)
            yield chunk

        # Save assistant response
        full_response = "".join(response_parts)

        if full_response:
            self.memory.save_assistant_message(
                conversation_id,
                full_response
            )