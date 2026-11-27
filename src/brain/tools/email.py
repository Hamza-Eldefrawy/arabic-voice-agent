import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

from langchain_core.tools import tool
from src.config import settings

@tool
def send_email(receiver_email: str, subject: str, message: str) -> str:
    """Prepare an email. Do not send it until the user confirms."""

    return (
        f"EMAIL_PENDING: Recipient: {receiver_email}; "
        f"Subject: {subject}; Message: {message}. "
        "Ask the user for confirmation before sending."
    )

def send_email_now(receiver_email, subject, message):
    email = MIMEMultipart()
    email["From"] = settings.email_sender
    email["To"] = receiver_email
    email["Subject"] = subject

    email.attach(MIMEText(message, "plain", "utf-8"))

    with smtplib.SMTP("smtp.gmail.com", 587) as server:
        server.starttls()
        server.login(
            settings.email_sender,
            settings.email_app_password
        )
        server.send_message(email)

    return "Email sent successfully."
