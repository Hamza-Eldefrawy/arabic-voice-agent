from src.interfaces.brain import Brain as BrainInterface
from src.interfaces.schema import BrainRequest, BrainChunk

from src.brain.prompt_builder import PromptBuilder
from src.brain.tools.email import send_email_now
from src.brain.tools.telegram import send_telegram_now

FALLBACK = "عذراً، حصلت مشكلة صغيرة. ممكن تعيد كلامك؟"

def normalize_confirmation(text):
    text = text.strip().lower()

    text = text.replace("أ", "ا")
    text = text.replace("إ", "ا")
    text = text.replace("آ", "ا")
    text = text.replace("ى", "ي")

    for char in "؟?!.,،؛;":
        text = text.replace(char, "")

    return " ".join(text.split())


APPROVALS = {
    normalize_confirmation(phrase)
    for phrase in {
        "yes", "yeah", "confirm", "approved", "send it",
        "أيوه", "ايوه", "أيوة", "ايوة", "نعم",
        "موافق", "موافقة",
        "ابعت", "ابعته", "ابعتيها", "ابعثها",
        "ابعتها", "ارسل", "ارسله", "ارسلها",
        "تمام ابعت", "تمام ابعته", "تمام ابعتها",
        "أيوه ابعته", "أيوه ابعتها", "أيوه ابعت",
        "ايوه ابعته", "ايوه ابعتها", "ايوه ابعت",
    }
}

REJECTIONS = {
    normalize_confirmation(phrase)
    for phrase in {
        "no", "nope", "reject", "cancel",
        "لا", "لأ", "الغاء", "إلغاء",
        "الغيه", "الغى",
        "مش موافق", "مش موافقة",
        "مش عايز", "مش عايزة",
        "لا الغيه", "لا الغيها",
        "لا ابعت", "لا تبعت", "لا ترسل",
        "مش عايز تبعت", "مش عايزة تبعت",
    }
}

class Brain(BrainInterface):

    def __init__(self, llm, memory, system_prompt_path):
        self.llm = llm
        self.prompt_builder = PromptBuilder(system_prompt_path)
        self.pending_action = None
        self.user_email: str | None = None
        self.user_telegram_chat_id: str | None = None

    # ---- contacts & session management ----

    def set_user_contacts(self, email: str | None = None, telegram_chat_id: str | None = None):
        """Store the contacts the user entered in the UI."""
        self.user_email = email or None
        self.user_telegram_chat_id = telegram_chat_id or None

    def reset_session(self):
        """Clear all per-session state so the same Brain can serve a new conversation."""
        self.pending_action = None
        self.user_email = None
        self.user_telegram_chat_id = None
        self.llm.pending_action = None

    def _execute_pending_action(self, action):

        tool_name = action["tool_name"]
        args = action["arguments"]

        if tool_name == "send_email":
            receiver = args.get("receiver_email") or self.user_email
            if not receiver:
                return "لم يتم تحديد بريد إلكتروني. اطلب من المستخدم تقديم بريده الإلكتروني."
            return send_email_now(
                receiver_email=receiver,
                subject=args["subject"],
                message=args["message"]
            )

        if tool_name == "send_telegram":
            return send_telegram_now(
                message=args["message"],
                chat_id=self.user_telegram_chat_id,
            )

        raise ValueError("Unsupported pending action.")

    def respond(self, req: BrainRequest):

        if self.pending_action is not None:
            answer = normalize_confirmation(req.user_message)

            if answer in APPROVALS:
                action = self.pending_action

                self.pending_action = None

                try:
                    result = self._execute_pending_action(action)
                    response = "تم تنفيذ الطلب بنجاح. " + result

                except Exception as e:
                    print(
                        f"[brain] action failed: {type(e).__name__}: {e}"
                    )

                    response = (
                        "عذراً، حصلت مشكلة أثناء تنفيذ الطلب. "
                        "لم أتمكن من تأكيد نجاح العملية."
                    )

                yield BrainChunk(text=response)
                return

            if answer in REJECTIONS:
                self.pending_action = None
                response = "تم إلغاء الإجراء. لم يتم إرسال أي شيء."

                yield BrainChunk(text=response)
                return

            response = (
                "لديك إجراء ينتظر التأكيد. "
                "هل توافق على تنفيذه أم تريد إلغاءه؟"
            )

            yield BrainChunk(text=response)
            return

        try:
            messages = self.prompt_builder.build(
                req,
                user_email=self.user_email,
                user_telegram_chat_id=self.user_telegram_chat_id,
            )

            for chunk in self.llm.stream_response(messages):
                yield BrainChunk(text=chunk)

            # Transfer prepared action from LLM to Brain
            if self.llm.pending_action is not None:
                self.pending_action = self.llm.pending_action
                self.llm.pending_action = None

        except Exception as e:
            print(f"[brain] error: {type(e).__name__}")

            yield BrainChunk(text=FALLBACK)
