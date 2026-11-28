"""One authentication page: Log in, Create account, Forgot password and Reset password views (no separate Sign Up page)."""
import streamlit as st

import auth
import components as C
import config
import mailer
import session

_THEME = C.inject_theme()   # the page follows the app theme: dark = cinematic dark glass, light = pale glass (styles/auth_light.css)
if _THEME == "light":
    st.html("<style>" + (config.APP_DIR / "styles" / "auth_light.css").read_text(encoding="utf-8") + "</style>")
C.static_notice()

VIEWS = ("login", "signup", "forgot", "reset")


def _go(view: str) -> None:
    st.session_state["auth_mode"] = view
    st.session_state.pop("auth_flash", None)


def _flash(kind: str, text: str) -> None:
    st.session_state["auth_flash"] = (kind, text)


def _msg(kind: str, items) -> None:
    """Application-level validation / status message (no browser-default validation bubbles)."""
    items = [items] if isinstance(items, str) else list(items)
    role = "alert" if kind == "err" else "status"
    body = items[0] if len(items) == 1 else "<ul>" + "".join(f"<li>{C.esc(i)}</li>" for i in items) + "</ul>"
    txt = C.esc(items[0]) if len(items) == 1 else body
    st.html(f'<div class="auth-msg {kind}" role="{role}">{txt}</div>')


# a reset link opens this page with ?reset=<token>
tok_q = st.query_params.get("reset")
if tok_q:
    st.session_state["reset_token"] = tok_q
    st.session_state["auth_mode"] = "reset"
    try:
        st.query_params.clear()
    except Exception:
        pass
mode = st.session_state.get("auth_mode", "login")
if mode not in VIEWS:
    mode = "login"
user = session.current_user()

with st.container(key="hero"):
    st.html(C.stage("doorway", "dark", "stage-hero"))
    C.topbar()
    with st.container(key="auth_wrap"):
        with st.container(key="auth_card"):
            if user:
                st.html('<div class="eyebrow">CURIO · Account</div>'
                        f'<h1 class="auth-title">Welcome back,<br><em>{C.esc(user["name"].split()[0])}.</em></h1>'
                        '<p class="auth-sub">You are logged in. Your saved talks are waiting.</p>')
                st.page_link(C.PAGE_OBJS["profile"], label="Open my profile")
                st.page_link(C.PAGE_OBJS["library"], label="Go to the library")
            else:
                if mode in ("login", "signup"):
                    with st.container(key="auth_tabs", horizontal=True):
                        st.button("Log in", key="tab_login", type="primary" if mode == "login" else "secondary",
                                  on_click=_go, args=("login",), use_container_width=True)
                        st.button("Create account", key="tab_signup", type="primary" if mode == "signup" else "secondary",
                                  on_click=_go, args=("signup",), use_container_width=True)
                flash = st.session_state.pop("auth_flash", None)

                # ---------------- views (each in its own keyed container so the fade-in replays on switch) ----------------
                with st.container(key=f"auth_view_{mode}"):
                    if mode == "login":
                        st.html('<div class="eyebrow">Welcome back</div><h1 class="auth-title">Welcome back to <em>curiosity.</em></h1>'
                                '<p class="auth-sub">Return to the ideas worth keeping.</p>')
                        if flash:
                            _msg(*flash)
                        with st.form("login_form", clear_on_submit=False):
                            email = st.text_input("Email address", key="li_email", autocomplete="email", placeholder="you@example.com")
                            pw = st.text_input("Password", type="password", key="li_pw", autocomplete="current-password")
                            keep = st.checkbox("Keep me signed in for 14 days", value=True, key="li_keep")
                            ok = st.form_submit_button("Log in", type="primary", use_container_width=True)
                        if ok:
                            errs = [m for m, v in (("Enter your email address.", email.strip()), ("Enter your password.", pw)) if not v]
                            if errs:
                                _msg("err", errs)
                            else:
                                uid, err = auth.authenticate(email, pw)
                                if err:
                                    _msg("err", err)
                                else:
                                    session.login_user(uid, keep)
                                    st.session_state["auth_mode"] = "login"
                                    st.switch_page(C.PAGE_OBJS["profile"])
                        st.html('<p class="auth-fine">Unticked, you are signed out when the browser closes, and the session ends after one day.</p>')
                        with st.container(key="auth_links", horizontal=True):
                            st.button("Forgot password?", key="lnk_forgot", on_click=_go, args=("forgot",))
                            st.button("New here? Create an account", key="lnk_to_signup", on_click=_go, args=("signup",))

                    elif mode == "signup":
                        st.html('<div class="eyebrow">Join CURIO</div><h1 class="auth-title">Make room for <em>new ideas.</em></h1>'
                                '<p class="auth-sub">Build a library of talks that stay with you.</p>')
                        with st.form("signup_form", clear_on_submit=False):
                            name = st.text_input("Your name", key="su_name", autocomplete="name")
                            email = st.text_input("Email address", key="su_email", autocomplete="email", placeholder="you@example.com")
                            pw = st.text_input("Password", type="password", key="su_pw", autocomplete="new-password",
                                               placeholder=f"{auth.MIN_PW}+ characters, with a number")
                            pw2 = st.text_input("Confirm password", type="password", key="su_pw2", autocomplete="new-password")
                            ok = st.form_submit_button("Create account", type="primary", use_container_width=True)
                        if ok:
                            missing = [m for m, v in (("Enter your name.", name.strip()), ("Enter your email address.", email.strip()),
                                                      ("Choose a password.", pw), ("Confirm your password.", pw2)) if not v]
                            if missing:
                                _msg("err", missing)
                            else:
                                uid, err = auth.register(email, name, pw, pw2)
                                if err:
                                    _msg("err", err)
                                else:
                                    session.login_user(uid, True)
                                    st.session_state["auth_mode"] = "login"
                                    st.switch_page(C.PAGE_OBJS["profile"])
                        st.html('<p class="auth-fine">Passwords are stored as salted hashes. We do not verify email addresses.</p>')
                        with st.container(key="auth_links", horizontal=True):
                            st.button("Already have an account? Log in", key="lnk_to_login", on_click=_go, args=("login",))

                    elif mode == "forgot":
                        st.html('<div class="eyebrow">Password help</div><h1 class="auth-title">Forgot your <em>password?</em></h1>'
                                '<p class="auth-sub">Enter the email you registered with and we will send a link to choose a new one.</p>')
                        sent = st.session_state.pop("forgot_result", None)
                        if sent:
                            _msg(*sent)
                        with st.form("forgot_form", clear_on_submit=False):
                            email = st.text_input("Email address", key="fp_email", autocomplete="email", placeholder="you@example.com")
                            ok = st.form_submit_button("Send reset link", type="primary", use_container_width=True)
                        if ok:
                            em = email.strip()
                            if not em or not auth.EMAIL_RE.match(em.lower()):
                                _msg("err", "Enter a valid email address.")
                            else:
                                m = mailer.mode()
                                token = auth.request_reset(em)          # None for unknown emails; the reply below never says which
                                if m == "unconfigured":
                                    st.session_state["forgot_result"] = ("err", "Password reset email is not set up on this server, so nothing was sent. "
                                                                         "The administrator needs to configure email (see the README).")
                                elif token is None:
                                    st.session_state["forgot_result"] = ("ok", "If an account exists for that address, a reset link has been sent. "
                                                                         f"It works once and expires in {auth.RESET_MINUTES} minutes.") if m == "smtp" else \
                                        ("ok", "Development mode: no email is sent. If an account exists for that address, a reset link was written to "
                                               "the dev file on the computer running CURIO.")
                                else:
                                    res = mailer.send_reset(em.lower(), token)
                                    if res.mode == "smtp" and res.delivered:
                                        st.session_state["forgot_result"] = ("ok", "If an account exists for that address, a reset link has been sent. "
                                                                             f"It works once and expires in {auth.RESET_MINUTES} minutes.")
                                    elif res.mode == "dev_file":
                                        st.session_state["forgot_result"] = ("ok", "Development mode: no email is sent. If an account exists for that address, "
                                                                             "a reset link was written to the dev file on the computer running CURIO.")
                                    else:
                                        st.session_state["forgot_result"] = ("err", "We could not send the email just now. Please try again in a few minutes.")
                                st.rerun()
                        with st.container(key="auth_links", horizontal=True):
                            st.button("Back to log in", key="lnk_back_login", on_click=_go, args=("login",))

                    else:  # reset
                        token = st.session_state.get("reset_token", "")
                        valid = auth.reset_token_valid(token)
                        st.html('<div class="eyebrow">Reset password</div><h1 class="auth-title">Choose a <em>new password.</em></h1>'
                                '<p class="auth-sub">Pick something you have not used elsewhere.</p>')
                        if not valid:
                            _msg("err", "This reset link has expired or was already used. Request a new one.")
                            with st.container(key="auth_links", horizontal=True):
                                st.button("Request a new link", key="lnk_new_reset", on_click=_go, args=("forgot",))
                                st.button("Back to log in", key="lnk_back_login2", on_click=_go, args=("login",))
                        else:
                            with st.form("reset_form", clear_on_submit=False):
                                p1 = st.text_input("New password", type="password", key="rp_pw", autocomplete="new-password",
                                                   placeholder=f"{auth.MIN_PW}+ characters, with a number")
                                p2 = st.text_input("Confirm new password", type="password", key="rp_pw2", autocomplete="new-password")
                                ok = st.form_submit_button("Set new password", type="primary", use_container_width=True)
                            if ok:
                                if not p1 or not p2:
                                    _msg("err", "Enter and confirm your new password.")
                                else:
                                    err = auth.reset_password(token, p1, p2)
                                    if err:
                                        _msg("err", err)
                                    else:
                                        st.session_state.pop("reset_token", None)
                                        _go("login")
                                        _flash("ok", "Your password has been changed. Log in with the new one.")
                                        st.rerun()
    with st.container(key="hero_foot_row", horizontal=True):
        st.html('<span class="mono" style="font-size:.64rem;letter-spacing:.14em;text-transform:uppercase;color:rgba(var(--gr),.75)">Your saved talks stay on your account</span>')
        with st.container(key="hero_foot_links", horizontal=True):
            for k, lbl in (("help", "Help"), ("privacy", "Privacy"), ("terms", "Terms")):
                st.page_link(C.PAGE_OBJS[k], label=lbl)
