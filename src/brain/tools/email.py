import smtplib

from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

def send_email(
    receiver_email: str,
    subject: str,
    message: str,
    sender_email: str,
    app_password: str
) -> str:

    """Send an email to the specified recipient."""

    email = MIMEMultipart()

    email["From"] = sender_email
    email["To"] = receiver_email
    email["Subject"] = subject

    email.attach(
        MIMEText(message, "plain", "utf-8")
    )

    with smtplib.SMTP("smtp.gmail.com", 587) as server:
        server.starttls()
        server.login(sender_email, app_password)
        server.send_message(email)

    return "Email sent successfully."