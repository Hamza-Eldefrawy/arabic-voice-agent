import requests

from langchain_core.tools import tool
from src.config import settings

@tool
def send_telegram(message: str) -> str:
    """Prepare a Telegram message. Do not send it until the user confirms."""

    return (
        f"TELEGRAM_PENDING: Message: {message}. "
        "Ask the user for confirmation before sending."
    )


def send_telegram_now(message):
    url = (
        "https://api.telegram.org/bot"
        f"{settings.telegram_bot_token}/sendMessage"
    )

    response = requests.post(
        url,
        json={
            "chat_id": settings.telegram_chat_id,
            "text": message
        },
        timeout=15
    )

    response.raise_for_status()
    return "Telegram message sent successfully."