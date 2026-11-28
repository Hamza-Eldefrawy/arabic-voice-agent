from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

class PromptBuilder:

    def __init__(self, system_prompt_path):
        path = Path(system_prompt_path)

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        self.system_prompt = path.read_text(encoding="utf-8")

    def build(self, req):
        messages = [
            {
                "role": "system",
                "content": self.system_prompt
            }
        ]

        # Add previous conversation messages
        for message in req.conversation_history:
            messages.append({
                "role": message.role,
                "content": message.content
            })

        # Add the current user message
        messages.append({
            "role": "user",
            "content": req.user_message
        })

        return messages