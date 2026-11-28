"""Authentication storage and rules for CURIO. Pure Python + SQLite (no Streamlit calls) so it can be unit tested.

Security model (honest summary)
- Passwords: salted scrypt (hashlib.scrypt); PBKDF2-HMAC-SHA256 fallback if scrypt is unavailable. Never stored in plain text.
- Sessions: a random 256-bit token is given to the browser; only its SHA-256 hash is stored, so a copied database
  cannot be replayed. Sessions expire after 14 days and can be revoked (logout, password change, account deletion).
- Lockout: 5 failed logins for one email within 10 minutes blocks further attempts for the rest of that window.
- Password reset: a random 256-bit single-use token valid for 30 minutes; only its SHA-256 hash is stored. Using it revokes every
  session. Delivery is by SMTP (see mailer.py); the app never says an email was sent unless the SMTP server accepted it.
- NOT provided: email verification of new accounts, MFA. The app does not claim them.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from typing import List, Optional, Tuple

import config

SESSION_DAYS = 14
MAX_FAILS = 5
WINDOW_S = 600
MIN_PW = 10
log = logging.getLogger("curio.auth")   # events only: account ids, never emails, passwords or tokens
RESET_MINUTES = 30
RESET_MAX_PER_HOUR = 3
SHORT_SESSION_DAYS = 1      # used when "Remember me" is off
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]{2,}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
  pw_hash TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS sessions(token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  created REAL NOT NULL, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS saved_talks(user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE, talk_id INTEGER NOT NULL,
  saved REAL NOT NULL, PRIMARY KEY(user_id, talk_id));
CREATE TABLE IF NOT EXISTS login_attempts(email TEXT NOT NULL, ts REAL NOT NULL, ok INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS password_resets(token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  created REAL NOT NULL, expires REAL NOT NULL, used INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS idx_resets_user ON password_resets(user_id, created);
CREATE INDEX IF NOT EXISTS idx_attempts_email_ts ON login_attempts(email, ts);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
"""


def db_path() -> str:
    return os.environ.get("CURIO_DB_PATH") or str(config.DB_PATH)


@contextmanager
def conn():
    p = db_path()
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    c = sqlite3.connect(p, timeout=10)
    c.execute("PRAGMA foreign_keys=ON")
    c.executescript(SCHEMA)
    try:
        yield c
        c.commit()
    finally:
        c.close()


# ---- passwords ----
def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    try:
        h = hashlib.scrypt(pw.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
        return f"scrypt${salt.hex()}${h.hex()}"
    except (AttributeError, ValueError):
        h = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 310_000, 32)
        return f"pbkdf2${salt.hex()}${h.hex()}"


def verify_password(pw: str, stored: str) -> bool:
    try:
        kind, salt_h, hash_h = stored.split("$")
        salt, want = bytes.fromhex(salt_h), bytes.fromhex(hash_h)
        if kind == "scrypt":
            got = hashlib.scrypt(pw.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
        else:
            got = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 310_000, 32)
        return hmac.compare_digest(got, want)
    except Exception:
        return False


def check_password_rules(pw: str, email: str = "") -> Optional[str]:
    if len(pw) < MIN_PW:
        return f"Use at least {MIN_PW} characters."
    if pw.lower() in {"password123", "1234567890", "qwertyuiop"} or (email and pw.lower() == email.lower()):
        return "That password is too easy to guess."
    if not (any(c.isalpha() for c in pw) and any(c.isdigit() for c in pw)):
        return "Mix letters and at least one number."
    return None


def _norm(email: str) -> str:
    return (email or "").strip().lower()


# ---- accounts ----
def register(email: str, name: str, pw: str, pw2: str) -> Tuple[Optional[int], Optional[str]]:
    email, name = _norm(email), (name or "").strip()
    if not name:
        return None, "Please enter your name."
    if not EMAIL_RE.match(email):
        return None, "Enter a valid email address."
    if pw != pw2:
        return None, "The two passwords do not match."
    bad = check_password_rules(pw, email)
    if bad:
        return None, bad
    with conn() as c:
        if c.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone():
            return None, "An account with that email already exists. Try logging in instead."
        cur = c.execute("INSERT INTO users(email,name,pw_hash,created) VALUES(?,?,?,?)", (email, name[:80], hash_password(pw), time.time()))
        log.info("account created uid=%s", cur.lastrowid)
        return cur.lastrowid, None


def _recent_fails(c, email: str) -> int:
    since = time.time() - WINDOW_S
    last_ok = c.execute("SELECT MAX(ts) FROM login_attempts WHERE email=? AND ok=1", (email,)).fetchone()[0] or 0
    return c.execute("SELECT COUNT(*) FROM login_attempts WHERE email=? AND ok=0 AND ts>?", (email, max(since, last_ok))).fetchone()[0]


def authenticate(email: str, pw: str) -> Tuple[Optional[int], Optional[str]]:
    email = _norm(email)
    with conn() as c:
        if _recent_fails(c, email) >= MAX_FAILS:
            log.warning("login blocked by lockout")
            return None, "Too many failed attempts. Please wait about 10 minutes and try again."
        row = c.execute("SELECT id, pw_hash FROM users WHERE email=?", (email,)).fetchone()
        ok = bool(row) and verify_password(pw, row[1])
        if not row:
            hash_password(pw)  # similar cost for unknown emails
        c.execute("INSERT INTO login_attempts(email,ts,ok) VALUES(?,?,?)", (email, time.time(), 1 if ok else 0))
        c.execute("DELETE FROM login_attempts WHERE ts<?", (time.time() - 86400,))   # keep a day of history, not forever
        c.execute("DELETE FROM sessions WHERE expires<?", (time.time(),))             # drop expired sessions
        if not ok:
            log.warning("login failed (recent failures for this account: %s)", _recent_fails(c, email))
            return None, "That email and password do not match."
        log.info("login ok uid=%s", row[0])
        return row[0], None


def get_user(uid: int) -> Optional[dict]:
    with conn() as c:
        r = c.execute("SELECT id,email,name,created FROM users WHERE id=?", (uid,)).fetchone()
    return dict(zip(("id", "email", "name", "created"), r)) if r else None


def change_password(uid: int, old: str, new: str, new2: str) -> Optional[str]:
    if new != new2:
        return "The two new passwords do not match."
    with conn() as c:
        r = c.execute("SELECT pw_hash,email FROM users WHERE id=?", (uid,)).fetchone()
        if not r or not verify_password(old, r[0]):
            return "Your current password is not correct."
        bad = check_password_rules(new, r[1])
        if bad:
            return bad
        c.execute("UPDATE users SET pw_hash=? WHERE id=?", (hash_password(new), uid))
        c.execute("DELETE FROM sessions WHERE user_id=?", (uid,))   # revoke every session after a password change
    return None


def delete_account(uid: int, pw: str) -> Optional[str]:
    with conn() as c:
        r = c.execute("SELECT pw_hash FROM users WHERE id=?", (uid,)).fetchone()
        if not r or not verify_password(pw, r[0]):
            return "Password not correct. Nothing was deleted."
        c.execute("DELETE FROM users WHERE id=?", (uid,))   # cascades to sessions and saved talks
    return None


# ---- sessions ----
def _th(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(uid: int, remember: bool = True) -> str:
    token = secrets.token_urlsafe(32)
    now = time.time()
    days = SESSION_DAYS if remember else SHORT_SESSION_DAYS
    with conn() as c:
        c.execute("DELETE FROM sessions WHERE expires<?", (now,))
        c.execute("INSERT INTO sessions(token_hash,user_id,created,expires) VALUES(?,?,?,?)", (_th(token), uid, now, now + days * 86400))
    return token


def user_for_token(token: str) -> Optional[dict]:
    if not token or len(token) > 200:
        return None
    with conn() as c:
        r = c.execute("SELECT user_id FROM sessions WHERE token_hash=? AND expires>?", (_th(token), time.time())).fetchone()
    return get_user(r[0]) if r else None


def delete_session(token: str) -> None:
    with conn() as c:
        c.execute("DELETE FROM sessions WHERE token_hash=?", (_th(token or ""),))


def revoke_all(uid: int) -> None:
    with conn() as c:
        c.execute("DELETE FROM sessions WHERE user_id=?", (uid,))


# ---- saved talks ----
def saved_ids(uid: int) -> List[int]:
    with conn() as c:
        return [r[0] for r in c.execute("SELECT talk_id FROM saved_talks WHERE user_id=? ORDER BY saved DESC", (uid,))]


def set_saved(uid: int, talk_id: int, on: bool) -> None:
    with conn() as c:
        if on:
            c.execute("INSERT OR IGNORE INTO saved_talks(user_id,talk_id,saved) VALUES(?,?,?)", (uid, int(talk_id), time.time()))
        else:
            c.execute("DELETE FROM saved_talks WHERE user_id=? AND talk_id=?", (uid, int(talk_id)))


# ---- password reset ----
def request_reset(email: str) -> Optional[str]:
    """Create a reset token for a registered email and return it (the CALLER must only deliver it by email/dev file).
    Returns None for unknown emails and when the per-hour limit is hit; callers must not reveal which."""
    email = _norm(email)
    if not EMAIL_RE.match(email):
        return None
    now = time.time()
    with conn() as c:
        row = c.execute("SELECT id FROM users WHERE email=?", (email,)).fetchone()
        c.execute("DELETE FROM password_resets WHERE expires<?", (now - 86400,))
        if not row:
            return None
        uid = row[0]
        if c.execute("SELECT COUNT(*) FROM password_resets WHERE user_id=? AND created>?", (uid, now - 3600)).fetchone()[0] >= RESET_MAX_PER_HOUR:
            return None
        c.execute("UPDATE password_resets SET used=1 WHERE user_id=? AND used=0", (uid,))   # only the newest link works
        token = secrets.token_urlsafe(32)
        c.execute("INSERT INTO password_resets(token_hash,user_id,created,expires,used) VALUES(?,?,?,?,0)",
                  (_th(token), uid, now, now + RESET_MINUTES * 60))
    log.info("password reset requested uid=%s", uid)
    return token


def reset_token_valid(token: str) -> bool:
    if not token or len(token) > 200:
        return False
    with conn() as c:
        return bool(c.execute("SELECT 1 FROM password_resets WHERE token_hash=? AND used=0 AND expires>?", (_th(token), time.time())).fetchone())


def reset_password(token: str, new: str, new2: str) -> Optional[str]:
    """Set a new password with a valid token. Returns an error message or None. The token is consumed atomically."""
    if new != new2:
        return "The two passwords do not match."
    if not token or len(token) > 200:
        return "This reset link is not valid. Request a new one."
    with conn() as c:
        r = c.execute("SELECT r.user_id,u.email FROM password_resets r JOIN users u ON u.id=r.user_id "
                      "WHERE r.token_hash=? AND r.used=0 AND r.expires>?", (_th(token), time.time())).fetchone()
        if not r:
            return "This reset link has expired or was already used. Request a new one."
        bad = check_password_rules(new, r[1])
        if bad:
            return bad            # the token stays valid so the user can try another password
        cur = c.execute("UPDATE password_resets SET used=1 WHERE token_hash=? AND used=0", (_th(token),))
        if cur.rowcount != 1:     # lost a race with another use of the same link
            return "This reset link has expired or was already used. Request a new one."
        c.execute("UPDATE users SET pw_hash=? WHERE id=?", (hash_password(new), r[0]))
        c.execute("DELETE FROM sessions WHERE user_id=?", (r[0],))
        c.execute("DELETE FROM login_attempts WHERE email=?", (r[1],))
    log.info("password reset completed uid=%s (all sessions revoked)", r[0])
    return None
