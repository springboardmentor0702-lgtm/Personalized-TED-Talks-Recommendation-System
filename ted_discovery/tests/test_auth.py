"""Auth unit tests (no browser). Run: python -m pytest ted_discovery/tests/test_auth.py"""
import os, sqlite3, sys, time, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest

@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("CURIO_DB_PATH", str(tmp_path / "t.db"))
    import auth; return auth

def mk(auth, e="a@b.co"): return auth.register(e, "Ann", "long-pass-1", "long-pass-1")[0]

def test_register_and_login(db):
    uid = mk(db); assert uid and db.authenticate("A@B.co", "long-pass-1")[0] == uid
def test_wrong_password(db):
    mk(db); assert db.authenticate("a@b.co", "nope-nope-1")[0] is None
def test_duplicate(db):
    mk(db); assert "already" in db.register("A@b.co", "X", "long-pass-1", "long-pass-1")[1]
def test_rules(db):
    assert db.register("a@b.co", "A", "short1", "short1")[1]
    assert db.register("a@b.co", "A", "longpassword", "longpassword")[1]   # no digit
    assert db.register("a@b.co", "A", "long-pass-1", "other-pass-1")[1]
    assert db.register("bad", "A", "long-pass-1", "long-pass-1")[1]
def test_hash_not_plaintext(db):
    mk(db); h = sqlite3.connect(os.environ["CURIO_DB_PATH"]).execute("select pw_hash from users").fetchone()[0]
    assert "long-pass-1" not in h and h.split("$")[0] in ("scrypt", "pbkdf2")
def test_salt_unique(db):
    assert db.hash_password("x1x1x1x1x1") != db.hash_password("x1x1x1x1x1")
def test_lockout(db):
    mk(db)
    for _ in range(5): db.authenticate("a@b.co", "bad-bad-11")
    assert "Too many" in db.authenticate("a@b.co", "long-pass-1")[1]
def test_session_token_hashed_and_revocable(db):
    uid = mk(db); t = db.create_session(uid)
    stored = sqlite3.connect(os.environ["CURIO_DB_PATH"]).execute("select token_hash from sessions").fetchone()[0]
    assert t not in stored and db.user_for_token(t)["id"] == uid
    db.delete_session(t); assert db.user_for_token(t) is None
def test_session_expiry(db):
    uid = mk(db); t = db.create_session(uid)
    c = sqlite3.connect(os.environ["CURIO_DB_PATH"]); c.execute("update sessions set expires=?", (time.time() - 1,)); c.commit()
    assert db.user_for_token(t) is None
def test_saved_talks_per_user(db):
    a, b = mk(db), mk(db, "b@b.co"); db.set_saved(a, 5, True); db.set_saved(a, 5, True)
    assert db.saved_ids(a) == [5] and db.saved_ids(b) == []
    db.set_saved(a, 5, False); assert db.saved_ids(a) == []
def test_password_change_revokes_sessions(db):
    uid = mk(db); t = db.create_session(uid)
    assert db.change_password(uid, "long-pass-1", "new-pass-22", "new-pass-22") is None and db.user_for_token(t) is None
    assert db.authenticate("a@b.co", "new-pass-22")[0] == uid
def test_delete_cascades(db):
    uid = mk(db); t = db.create_session(uid); db.set_saved(uid, 9, True)
    assert db.delete_account(uid, "wrong-pass-1")
    assert db.delete_account(uid, "long-pass-1") is None
    assert db.user_for_token(t) is None and db.saved_ids(uid) == []
def test_garbage_token(db):
    assert db.user_for_token("") is None and db.user_for_token("x" * 500) is None
