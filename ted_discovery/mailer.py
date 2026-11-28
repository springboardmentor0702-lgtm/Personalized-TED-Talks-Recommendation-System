"""Password-reset email delivery for CURIO. Standard library only (smtplib).

Configuration is by environment variables (nothing is hard-coded, no secrets in the repo):
  CURIO_SMTP_HOST       SMTP server host name (required to send real email)
  CURIO_SMTP_PORT       default 587
  CURIO_SMTP_SECURITY   starttls (default) | ssl | none
  CURIO_SMTP_USER / CURIO_SMTP_PASSWORD   optional login
  CURIO_MAIL_FROM       sender address (required with a host)
  CURIO_PUBLIC_URL      base URL used in the reset link, e.g. http://localhost:8501 (default)
  CURIO_DEV_RESET=1     LOCAL DEVELOPMENT ONLY. No email is sent: the reset link is appended to data/dev_reset_links.txt
                        on the machine running CURIO. Never enable on a shared or public server.

send_reset() returns a SendResult. `delivered` is True ONLY when the SMTP server accepted the message.
"""
from __future__ import annotations

import os
import smtplib
import ssl
import time
from dataclasses import dataclass
from email.message import EmailMessage
from pathlib import Path

import config


@dataclass
class SendResult:
    mode: str          # "smtp" | "dev_file" | "unconfigured" | "failed"
    delivered: bool    # an SMTP server accepted the message
    detail: str = ""


def mode() -> str:
    if os.environ.get("CURIO_SMTP_HOST") and os.environ.get("CURIO_MAIL_FROM"):
        return "smtp"
    if os.environ.get("CURIO_DEV_RESET") == "1":
        return "dev_file"
    return "unconfigured"


def public_url() -> str:
    return (os.environ.get("CURIO_PUBLIC_URL") or "http://localhost:8501").rstrip("/")


def reset_link(token: str) -> str:
    return f"{public_url()}/login?reset={token}"


def dev_file() -> Path:
    return Path(os.environ.get("CURIO_DEV_RESET_FILE") or (Path(config.DB_PATH).parent / "dev_reset_links.txt"))


def send_reset(to: str, token: str) -> SendResult:
    m = mode()
    link = reset_link(token)
    if m == "unconfigured":
        return SendResult("unconfigured", False, "Email delivery is not configured on this server.")
    if m == "dev_file":
        f = dev_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {to}  {link}\n")
        return SendResult("dev_file", False, f"Development mode: link written to {f}")
    msg = EmailMessage()
    msg["Subject"] = "Reset your CURIO password"
    msg["From"] = os.environ["CURIO_MAIL_FROM"]
    msg["To"] = to
    msg.set_content(
        f"Someone asked to reset the password for this CURIO account.\n\nOpen this link within {30} minutes to choose a new password:\n{link}\n\n"
        "The link works once. If you did not ask for this, ignore this email; your password has not changed.\n")
    host = os.environ["CURIO_SMTP_HOST"]
    port = int(os.environ.get("CURIO_SMTP_PORT") or 587)
    sec = (os.environ.get("CURIO_SMTP_SECURITY") or "starttls").lower()
    try:
        ctx = ssl.create_default_context()
        if sec == "ssl":
            srv = smtplib.SMTP_SSL(host, port, timeout=10, context=ctx)
        else:
            srv = smtplib.SMTP(host, port, timeout=10)
        with srv:
            srv.ehlo()
            if sec == "starttls":
                srv.starttls(context=ctx)
                srv.ehlo()
            user = os.environ.get("CURIO_SMTP_USER")
            if user:
                srv.login(user, os.environ.get("CURIO_SMTP_PASSWORD", ""))
            refused = srv.send_message(msg)
        if refused:
            return SendResult("failed", False, "The SMTP server refused the recipient.")
        return SendResult("smtp", True, "")
    except Exception as exc:
        return SendResult("failed", False, f"{type(exc).__name__}")
