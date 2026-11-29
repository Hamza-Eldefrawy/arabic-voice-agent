import requests

from langchain_core.tools import tool
from src.config import settings

@tool
def send_telegram(message: str) -> str:
    """Prepare a Telegram message. It is NOT sent now; the user must confirm first."""

    return (
        f"TELEGRAM_PENDING: Message: {message}. "
        "Read this to the user and ask for confirmation. "
        "It has NOT been sent."
    )

def send_telegram_now(message, chat_id=None):

    target = chat_id or settings.telegram_chat_id
    if not settings.telegram_bot_token or not target:
        raise RuntimeError("Telegram configuration is missing.")

    url = (
        f"https://api.telegram.org/"
        f"bot{settings.telegram_bot_token}/sendMessage"
    )

    try:
        response = requests.post(
            url,
            json={"chat_id": target, "text": message},
            timeout=15,
        )

        result = response.json()

        if not result.get("ok"):
            description = result.get("description", "Unknown Telegram error")
            raise RuntimeError(f"Telegram API error: {description}")

    except requests.RequestException:
        raise RuntimeError("Telegram network error") from None

    return "Telegram message sent successfully."