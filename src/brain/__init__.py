from src.brain.tools.human_escal import escalate_to_human
from src.brain.tools.email import send_email
from src.brain.tools.telegram import send_telegram

tools = [send_email, send_telegram, escalate_to_human]  # keep existing tools + add escalate_to_human