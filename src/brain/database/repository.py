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
                .order_by(
                    Message.created_at.desc(),
                    Message.id.desc()
                )
                .limit(limit)
                .all()
            )

            messages.reverse()

            return [
                {"role": m.role, "content": m.content}
                for m in messages
            ]

    # Pending Actions

    def create_pending_action(
        self,
        conversation_id,
        tool_name,
        arguments,
        expiry_minutes=5
    ):
        with self.database.get_session() as session:

            # Cancel older actions that were not confirmed
            session.query(PendingAction).filter(
                PendingAction.conversation_id == conversation_id,
                PendingAction.status == "pending"
            ).update(
                {"status": "cancelled"},
                synchronize_session=False
            )

            action = PendingAction(
                conversation_id=conversation_id,
                tool_name=tool_name,
                arguments=arguments,
                status="pending",
                expires_at=(
                    datetime.now(timezone.utc)
                    + timedelta(minutes=expiry_minutes)
                )
            )

            session.add(action)
            session.commit()

            return action.id

    def get_pending_action(self, conversation_id):
        with self.database.get_session() as session:
            now = datetime.now(timezone.utc)

            # Expire old actions
            session.query(PendingAction).filter(
                PendingAction.conversation_id == conversation_id,
                PendingAction.status == "pending",
                PendingAction.expires_at <= now
            ).update(
                {"status": "expired"},
                synchronize_session=False
            )

            session.commit()

            return (
                session.query(PendingAction)
                .filter(
                    PendingAction.conversation_id == conversation_id,
                    PendingAction.status == "pending",
                    PendingAction.expires_at > now
                )
                .order_by(PendingAction.created_at.desc())
                .first()
            )

    def update_pending_action(self, action_id, status):
        with self.database.get_session() as session:
            action = session.get(PendingAction, action_id)

            if not action or action.status != "pending":
                return False

            action.status = status
            session.commit()

            return True

    def claim_pending_action(self, action_id):
        with self.database.get_session() as session:
            now = datetime.now(timezone.utc)

            # Only one request can claim this action
            updated = (
                session.query(PendingAction)
                .filter(
                    PendingAction.id == action_id,
                    PendingAction.status == "pending",
                    PendingAction.expires_at > now
                )
                .update(
                    {"status": "processing"},
                    synchronize_session=False
                )
            )

            session.commit()

            if updated != 1:
                return None

            action = session.get(PendingAction, action_id)

            return {
                "id": action.id,
                "tool_name": action.tool_name,
                "arguments": action.arguments,
                "conversation_id": action.conversation_id
            }

    def finish_pending_action(self, action_id, status):
        allowed_statuses = {
            "completed",
            "failed",
            "rejected",
            "cancelled"
        }

        if status not in allowed_statuses:
            raise ValueError("Invalid pending action status.")

        with self.database.get_session() as session:
            updated = (
                session.query(PendingAction)
                .filter(
                    PendingAction.id == action_id,
                    PendingAction.status == "processing"
                )
                .update(
                    {"status": status},
                    synchronize_session=False
                )
            )

            session.commit()

            return updated == 1