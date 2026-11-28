"""Streamlit-side session handling for CURIO auth.

Cookie limitation (documented, see README): Streamlit 1.x cannot set response cookies from Python, so the browser
cookie `curio_session` is written by a small script. It is therefore readable by page JavaScript (not HttpOnly) and
the app must not be exposed publicly. The token is random, hashed in the database, expiring and revocable.
"""
from __future__ import annotations

import inspect
from typing import List, Optional

import streamlit as st

import auth
import config

COOKIE = "curio_session"
_JS = {"unsafe_allow_javascript": True} if "unsafe_allow_javascript" in inspect.signature(st.html).parameters else {}


def current_user() -> Optional[dict]:
    return st.session_state.get("user")


def revalidate() -> None:
    """Called on every page load: restore the user from the cookie, or drop a revoked/expired session."""
    tok = st.session_state.get("auth_token")
    if not tok and not st.session_state.get("_cookie_checked"):
        st.session_state["_cookie_checked"] = True
        try:
            tok = st.context.cookies.get(COOKIE)
        except Exception:
            tok = None
    if not tok:
        return
    u = auth.user_for_token(tok)
    if u:
        st.session_state["user"], st.session_state["auth_token"] = u, tok
    else:   # revoked, expired or deleted
        st.session_state.pop("user", None)
        st.session_state.pop("auth_token", None)
        st.session_state["_clear_cookie"] = True


def login_user(uid: int, remember: bool = True) -> None:
    tok = auth.create_session(uid, remember)
    st.session_state["_cookie_remember"] = remember
    st.session_state["auth_token"] = tok
    st.session_state["user"] = auth.get_user(uid)
    st.session_state["_set_cookie"] = tok
    st.session_state["_cookie_checked"] = True
    apply_pending_save()


def logout() -> None:
    auth.delete_session(st.session_state.get("auth_token", ""))
    for k in ("user", "auth_token", "result", "spec", "history", "ctx"):
        st.session_state.pop(k, None)
    st.session_state["_clear_cookie"] = True


def cookie_script() -> None:
    """Emit one-shot cookie scripts queued by login/logout."""
    tok = st.session_state.pop("_set_cookie", None)
    if tok:
        # "Remember me" off: no max-age, so the browser drops the cookie when it closes (server side it also expires in 1 day)
        age = f" max-age={auth.SESSION_DAYS * 86400};" if st.session_state.get("_cookie_remember", True) else ""
        st.html(f'<script>document.cookie="{COOKIE}={tok}; path=/;{age} SameSite=Lax";</script>', **_JS)
    if st.session_state.pop("_clear_cookie", False):
        st.html(f'<script>document.cookie="{COOKIE}=; path=/; max-age=0; SameSite=Lax";</script>', **_JS)


def saved_ids() -> List[int]:
    u = current_user()
    return auth.saved_ids(u["id"]) if u else []


def toggle_save(talk_id: int) -> bool:
    """Returns False when the visitor must log in first (the talk is remembered and saved after login)."""
    u = current_user()
    if not u:
        st.session_state["pending_save"] = int(talk_id)
        return False
    on = int(talk_id) not in auth.saved_ids(u["id"])
    auth.set_saved(u["id"], int(talk_id), on)
    return True


def apply_pending_save() -> None:
    pend, u = st.session_state.pop("pending_save", None), current_user()
    if pend and u:
        auth.set_saved(u["id"], pend, True)
