from datetime import datetime, timezone, timedelta
from src.brain.database.models import Conversation, Message, PendingAction

class ConversationRepository:

    def __init__(self, database):
        self.database = database

    def create_conversation(self):
        with self.database.get_session() as session:
            conversation = Conversation()

            session.add(conversation)
            session.commit()

            return conversation.id

    def add_message(self, conversation_id, role, content):
        with self.database.get_session() as session:
            message = Message(
                conversation_id=conversation_id,
                role=role,
                content=content
            )

            session.add(message)
            session.commit()

            return message.id

    def get_history(self, conversation_id, limit=10):
        with self.database.get_session() as session:
            messages = (
                session.query(Message)
                .filter(Message.conversation_id == conversation_id)
                .order_by(Message.created_at.desc())
                .limit(limit)
                .all()
            )

            messages.reverse()

            return [
                {"role": m.role, "content": m.content}
                for m in messages
            ]

    def create_pending_action(self, conversation_id, tool_name, arguments, expiry_minutes=5):
        with self.database.get_session() as session:
            action = PendingAction(
                conversation_id=conversation_id,
                tool_name=tool_name,
                arguments=arguments,
                expires_at=datetime.now(timezone.utc) + timedelta(minutes=expiry_minutes)
            )

            session.add(action)
            session.commit()

            return action.id

    def get_pending_action(self, conversation_id):
        with self.database.get_session() as session:
            return (
                session.query(PendingAction)
                .filter(
                    PendingAction.conversation_id == conversation_id,
                    PendingAction.status == "pending",
                    PendingAction.expires_at > datetime.now(timezone.utc)
                )
                .order_by(PendingAction.created_at.desc())
                .first()
            )

    def update_pending_action(self, action_id, status):
        with self.database.get_session() as session:
            action = session.get(PendingAction, action_id)

            if not action:
                return False

            action.status = status
            session.commit()

            return True