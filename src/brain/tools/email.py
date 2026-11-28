import re
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

from langchain_core.tools import tool
from src.config import settings

EMAIL_PATTERN = r"[^@\s]+@[^@\s]+\.[^@\s]+"

@tool
def send_email(receiver_email: str, subject: str, message: str) -> str:
    """Prepare an email. It is NOT sent now; the user must confirm first."""

    if not re.fullmatch(EMAIL_PATTERN, receiver_email):
        return "INVALID_EMAIL: ask the user to spell the address again."

    return (
        f"EMAIL_PENDING: Recipient: {receiver_email}; "
        f"Subject: {subject}; Message: {message}. "
        "Read this summary to the user and ask for confirmation. "
        "It has NOT been sent."
    )


def send_email_now(receiver_email, subject, message):

    if not settings.smtp_user or not settings.smtp_password:
        raise RuntimeError("SMTP credentials are missing.")

    sender = settings.email_from or settings.smtp_user

    if not sender:
        raise RuntimeError("Email sender is missing.")

    email = MIMEMultipart()
    email["From"] = sender
    email["To"] = receiver_email
    email["Subject"] = subject

    email.attach(MIMEText(message, "plain", "utf-8"))

    with smtplib.SMTP(
        settings.smtp_host,
        settings.smtp_port,
        timeout=10
    ) as server:

        server.starttls()
        server.login(settings.smtp_user, settings.smtp_password)
        server.send_message(email)

    return "Email sent successfully."