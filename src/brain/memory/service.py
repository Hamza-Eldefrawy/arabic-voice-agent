class ConversationMemory:

    def __init__(self, repository, max_history=10):

        self.repository = repository
        self.max_history = max_history

    def get_messages(self, conversation_id):

        return self.repository.get_history(
            conversation_id,
            limit=self.max_history
        )

    def save_user_message(self, conversation_id, text):

        
        return self.repository.add_message(
            conversation_id,
            "user",
            text
        )

    def save_assistant_message(self, conversation_id, text):

        return self.repository.add_message(
            conversation_id,
            "assistant",
            text
        )