# src/brain/prompt_builder.py
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class PromptBuilder:

    def __init__(self, system_prompt_path, faq_path="src/brain/data/faq_policy.md"):
        prompt_file = Path(system_prompt_path)
        if not prompt_file.is_absolute():
            prompt_file = PROJECT_ROOT / prompt_file

        base_prompt = prompt_file.read_text(encoding="utf-8").strip()

        faq_file = Path(faq_path)
        if not faq_file.is_absolute():
            faq_file = PROJECT_ROOT / faq_file

        faq_content = faq_file.read_text(encoding="utf-8").strip() if faq_file.exists() else ""

        sections = [base_prompt]
        if faq_content:
            sections.append(
                "=== قاعدة معرفة الشركة (التزم بهذه المعلومات فقط ولا تخترع أرقام أو سياسات) ===\n"
                + faq_content
            )

        sections.append(
            "=== تعليمات الرد الصوتي والتحويل ===\n"
            "- رد باللهجة المصرية المهذبة والمختصرة (جملتين أو تلاتة بحد أقصى بدون رموز أو تنسيق Markdown).\n"
            "- لو السؤال مش موجود في قاعدة المعرفة أو العميل طلب التحدث مع موظف بشري، استخدم أداة التحويل escalate_to_human فوراً ولا تخمن."
            "- ممنوع استخدام البحث في الإنترنت (web_search) لطلبات التحويل أو الأسئلة الخاصة بالشركة."
        )

        self.system_prompt = "\n\n".join(sections)

    def build(self, req, user_email=None, user_telegram_chat_id=None):
        # Build a dynamic system prompt that includes user contacts when available
        parts = [self.system_prompt]
        contact_lines = []
        if user_email:
            contact_lines.append(f"- البريد الإلكتروني للمستخدم: {user_email}")
        if user_telegram_chat_id:
            contact_lines.append(f"- معرف تليجرام للمستخدم: {user_telegram_chat_id}")
        if contact_lines:
            parts.append(
                "=== بيانات التواصل الخاصة بالمستخدم (متوفرة مسبقاً، لا تسأل عنها) ===\n"
                + "\n".join(contact_lines) + "\n"
                "لو المستخدم طلب إرسال إيميل، استخدم بريده الإلكتروني المتوفر أعلاه مباشرة بدون ما تسأله تاني.\n"
                "لو المستخدم طلب إرسال تليجرام، ابعت مباشرة بدون ما تسأله عن معرفه."
            )

        messages = [
            {
                "role": "system",
                "content": "\n\n".join(parts)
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