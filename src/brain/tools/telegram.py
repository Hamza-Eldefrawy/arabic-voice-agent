import requests

def send_telegram(
    chat_id: str,
    message: str,
    bot_token: str
) -> str:

    """Send a Telegram message to a specified chat."""

    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"

    response = requests.post(
        url,
        json={
            "chat_id": chat_id,
            "text": message
        },
        timeout=15
    )

    response.raise_for_status()
    result = response.json()

    if result.get("ok"):
        return "Telegram message sent successfully."

    return "Failed to send Telegram message."