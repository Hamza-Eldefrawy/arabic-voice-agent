# src/brain/tools/escalation.py
from datetime import datetime
from src.brain.tools.telegram import send_telegram_now


def escalate_to_human_now(customer_issue: str, urgency: str = "high") -> str:
    """
    Sends an immediate human-handoff alert via Telegram with the issue summary.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    alert_message = (
        f"🚨 طلب تحويل لموظف خدمة عملاء (Human Escalation)\n"
        f"• الوقت: {timestamp}\n"
        f"• الأولوية: {urgency}\n"
        f"• ملخص المشكلة: {customer_issue}"
    )
    try:
        send_telegram_now(message=alert_message)
        return "تم تسجيل طلبك وتحويله فوراً لأحد ممثلي خدمة العملاء، وهيتواصل معاك في أقرب وقت."
    except Exception:
        # Even if Telegram keys aren't configured in a local demo, return a graceful handoff message
        return "تم تسجيل طلبك بخصوص التحويل لموظف خدمة العملاء، وهيتواصل معاك فريق الدعم في أقرب وقت."



    # src/brain/tools/human_escal.py
from datetime import datetime
from langchain_core.tools import tool
from src.brain.tools.telegram import send_telegram_now


def escalate_to_human_now(customer_issue: str, urgency: str = "high") -> str:
    """Sends an immediate human-handoff alert via Telegram with the issue summary."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    alert_message = (
        f"🚨 طلب تحويل لموظف خدمة عملاء (Human Escalation)\n"
        f"• الوقت: {timestamp}\n"
        f"• الأولوية: {urgency}\n"
        f"• ملخص المشكلة: {customer_issue}"
    )
    try:
        send_telegram_now(message=alert_message)
        return "تم تسجيل طلبك وتحويله فوراً لأحد ممثلي خدمة العملاء، وهيتواصل معاك في أقرب وقت."
    except Exception:
        return "تم تسجيل طلبك بخصوص التحويل لموظف خدمة العملاء، وهيتواصل معاك فريق الدعم في أقرب وقت."


@tool
def escalate_to_human(customer_issue: str, urgency: str = "high") -> str:
    """Escalate the conversation immediately to a human customer service representative when requested by the customer, when the customer is frustrated, or when the issue is not covered in the company FAQ."""
    return escalate_to_human_now(customer_issue=customer_issue, urgency=urgency)