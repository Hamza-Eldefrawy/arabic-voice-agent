from pathlib import Path

class PromptBuilder:

    def __init__(self, memory, system_prompt_path):

        self.memory = memory

        self.system_prompt = Path(system_prompt_path).read_text(
            encoding="utf-8"
        )

    def build(self, conversation_id, user_message):

        history = self.memory.get_messages(conversation_id)

        history.append({
            "role": "user",
            "content": user_message
        })

        conversation = []

        for message in history:

            if message["role"] == "user":
                role = "المستخدم"
            else:
                role = "المساعد"

            conversation.append(
                f"{role}: {message['content']}"
            )

        prompt = "\n".join(conversation)

        return self.system_prompt, prompt