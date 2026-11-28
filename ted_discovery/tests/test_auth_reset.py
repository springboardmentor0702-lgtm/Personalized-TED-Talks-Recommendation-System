"""Password-reset, mailer and schema-upgrade tests (no browser). SMTP delivery is tested against a local in-process SMTP server."""
import socket, sqlite3, sys, threading, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("CURIO_DB_PATH", str(tmp_path / "t.db"))
    for k in ("CURIO_SMTP_HOST", "CURIO_MAIL_FROM", "CURIO_DEV_RESET", "CURIO_SMTP_USER", "CURIO_SMTP_SECURITY", "CURIO_SMTP_PORT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CURIO_DEV_RESET_FILE", str(tmp_path / "dev.txt"))
    import auth
    return auth


def mk(auth, e="a@b.co", pw="long-pass-1"):
    return auth.register(e, "Ann", pw, pw)[0]


def test_unknown_email_gets_no_token(env):
    assert env.request_reset("nobody@x.co") is None and env.request_reset("not-an-email") is None


def test_token_hashed_valid_and_single_use(env):
    uid = mk(env)
    tok = env.request_reset("A@B.co")
    assert tok and env.reset_token_valid(tok)
    raw = open(env.db_path(), "rb").read()
    assert tok.encode() not in raw, "plain token must never be stored"
    assert env.reset_password(tok, "brand-new-pass-2", "brand-new-pass-2") is None
    assert env.authenticate("a@b.co", "brand-new-pass-2")[0] == uid
    assert env.authenticate("a@b.co", "long-pass-1")[0] is None
    assert not env.reset_token_valid(tok)
    assert "expired or was already used" in env.reset_password(tok, "another-pass-3", "another-pass-3")


def test_expired_token_rejected(env):
    mk(env)
    tok = env.request_reset("a@b.co")
    with env.conn() as c:
        c.execute("UPDATE password_resets SET expires=?", (time.time() - 1,))
    assert not env.reset_token_valid(tok)
    assert "expired" in env.reset_password(tok, "brand-new-pass-2", "brand-new-pass-2")


def test_new_request_invalidates_older_link(env):
    mk(env)
    t1 = env.request_reset("a@b.co"); t2 = env.request_reset("a@b.co")
    assert not env.reset_token_valid(t1) and env.reset_token_valid(t2)


def test_rate_limit_per_hour(env):
    mk(env)
    toks = [env.request_reset("a@b.co") for _ in range(env.RESET_MAX_PER_HOUR + 2)]
    assert all(toks[:env.RESET_MAX_PER_HOUR]) and toks[env.RESET_MAX_PER_HOUR] is None


def test_weak_or_mismatched_password_keeps_token_valid(env):
    mk(env)
    tok = env.request_reset("a@b.co")
    assert env.reset_password(tok, "short1", "short1")
    assert env.reset_password(tok, "brand-new-pass-2", "different-pass-2")
    assert env.reset_token_valid(tok)


def test_reset_revokes_sessions_and_lockout(env):
    uid = mk(env)
    s = env.create_session(uid)
    for _ in range(env.MAX_FAILS):
        env.authenticate("a@b.co", "wrong-pass-9")
    tok = env.request_reset("a@b.co")
    assert env.reset_password(tok, "brand-new-pass-2", "brand-new-pass-2") is None
    assert env.user_for_token(s) is None
    assert env.authenticate("a@b.co", "brand-new-pass-2")[0] == uid      # lockout cleared by a successful reset


def test_remember_me_off_gives_short_session(env):
    uid = mk(env)
    env.create_session(uid, remember=False); env.create_session(uid, remember=True)
    with env.conn() as c:
        spans = sorted(round((e - cr) / 86400) for cr, e in c.execute("SELECT created,expires FROM sessions"))
    assert spans == [env.SHORT_SESSION_DAYS, env.SESSION_DAYS]


def test_schema_upgrade_keeps_existing_users_and_saved_talks(tmp_path, monkeypatch):
    p = tmp_path / "old.db"
    monkeypatch.setenv("CURIO_DB_PATH", str(p))
    c = sqlite3.connect(p)   # the pre-reset schema, with real rows
    c.executescript("""CREATE TABLE users(id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT UNIQUE NOT NULL, name TEXT NOT NULL, pw_hash TEXT NOT NULL, created REAL NOT NULL);
    CREATE TABLE sessions(token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE, created REAL NOT NULL, expires REAL NOT NULL);
    CREATE TABLE saved_talks(user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE, talk_id INTEGER NOT NULL, saved REAL NOT NULL, PRIMARY KEY(user_id, talk_id));
    CREATE TABLE login_attempts(email TEXT NOT NULL, ts REAL NOT NULL, ok INTEGER NOT NULL);""")
    import importlib, auth
    importlib.reload(auth)
    h = auth.hash_password("legacy-pass-1")
    c.execute("INSERT INTO users(email,name,pw_hash,created) VALUES('old@x.co','Old',?,1)", (h,))
    c.execute("INSERT INTO saved_talks VALUES(1,42,1),(1,77,2)")
    c.commit(); c.close()
    uid, err = auth.authenticate("old@x.co", "legacy-pass-1")     # first connection upgrades the schema in place
    assert uid == 1 and err is None
    assert sorted(auth.saved_ids(1)) == [42, 77]
    assert auth.request_reset("old@x.co")                           # new table exists and works


# ---------------- mailer ----------------
def test_mailer_unconfigured_never_delivers(env):
    import mailer
    r = mailer.send_reset("a@b.co", "tok")
    assert (r.mode, r.delivered) == ("unconfigured", False)


def test_mailer_dev_file_is_not_delivery(env, monkeypatch, tmp_path):
    import mailer
    monkeypatch.setenv("CURIO_DEV_RESET", "1")
    r = mailer.send_reset("a@b.co", "TOK123")
    assert (r.mode, r.delivered) == ("dev_file", False)
    assert "TOK123" in (tmp_path / "dev.txt").read_text()


class _Sink(threading.Thread):
    """Minimal SMTP server that records what it is given (no external dependency)."""
    def __init__(self):
        super().__init__(daemon=True)
        self.s = socket.socket(); self.s.bind(("127.0.0.1", 0)); self.s.listen(1)
        self.port = self.s.getsockname()[1]; self.data = ""; self.rcpt = []

    def run(self):
        conn, _ = self.s.accept(); f = conn.makefile("rwb")
        def w(x): f.write((x + "\r\n").encode()); f.flush()
        w("220 sink ready")
        while True:
            line = f.readline().decode().strip()
            if not line: break
            u = line.upper()
            if u.startswith("EHLO") or u.startswith("HELO"): w("250 sink")
            elif u.startswith("MAIL"): w("250 ok")
            elif u.startswith("RCPT"): self.rcpt.append(line); w("250 ok")
            elif u == "DATA":
                w("354 go")
                while True:
                    l = f.readline().decode()
                    if l.strip() == ".": break
                    self.data += l
                w("250 queued")
            elif u == "QUIT": w("221 bye"); break
            else: w("250 ok")
        conn.close()


def test_mailer_smtp_delivers_to_local_server(env, monkeypatch):
    import mailer
    sink = _Sink(); sink.start()
    monkeypatch.setenv("CURIO_SMTP_HOST", "127.0.0.1"); monkeypatch.setenv("CURIO_SMTP_PORT", str(sink.port))
    monkeypatch.setenv("CURIO_SMTP_SECURITY", "none"); monkeypatch.setenv("CURIO_MAIL_FROM", "curio@example.test")
    monkeypatch.setenv("CURIO_PUBLIC_URL", "http://localhost:8501/")
    r = mailer.send_reset("a@b.co", "TOKXYZ")
    sink.join(5)
    assert (r.mode, r.delivered) == ("smtp", True)
    import email, email.policy
    body = email.message_from_string(sink.data, policy=email.policy.default).get_content()   # decode like a mail client would
    assert "a@b.co" in sink.rcpt[0] and "http://localhost:8501/login?reset=TOKXYZ" in body


def test_mailer_failure_is_reported_not_hidden(env, monkeypatch):
    import mailer
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()   # nothing listens here
    monkeypatch.setenv("CURIO_SMTP_HOST", "127.0.0.1"); monkeypatch.setenv("CURIO_SMTP_PORT", str(port))
    monkeypatch.setenv("CURIO_SMTP_SECURITY", "none"); monkeypatch.setenv("CURIO_MAIL_FROM", "curio@example.test")
    r = mailer.send_reset("a@b.co", "TOK")
    assert (r.mode, r.delivered) == ("failed", False)


def test_log_events_never_contain_secrets(env, caplog):
    import logging
    caplog.set_level(logging.INFO, logger="curio.auth")
    uid = mk(env, "secret.person@b.co", "very-secret-pass-1")
    env.authenticate("secret.person@b.co", "wrong-pass-123")
    tok = env.request_reset("secret.person@b.co")
    env.reset_password(tok, "another-secret-2", "another-secret-2")
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "account created" in text and "login failed" in text and "password reset requested" in text and "reset completed" in text
    for secret in ("secret.person@b.co", "very-secret-pass-1", "wrong-pass-123", "another-secret-2", tok):
        assert secret not in text
