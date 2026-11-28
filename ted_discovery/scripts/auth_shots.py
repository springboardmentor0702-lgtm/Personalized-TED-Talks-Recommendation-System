"""Screenshots of Login / Create account / Forgot / Reset in light and dark app theme. usage: auth_shots.py OUTDIR [sizes]"""
import sys, os, time, random
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import auth
from playwright.sync_api import sync_playwright
from tools import *
out = sys.argv[1]; os.makedirs(out, exist_ok=True); BASE = "http://localhost:8640"
em = f"shot{random.randint(1,10**9)}@example.com"; auth.register(em, "Shot", "good-pass-2026", "good-pass-2026")
with sync_playwright() as pw:
    for theme in ("light", "dark"):
        for size in ("desktop", "tablet", "mobile"):
            b, ctx = launch(pw, "light" if theme == "light" else "dark", VIEWPORTS[size]); p = ctx.new_page()
            goto(p, "/login", BASE, 2.5); set_theme(p, theme); time.sleep(1.5)   # switch theme ON the auth page with its own toggle
            time.sleep(1.2); p.screenshot(path=f"{out}/{theme}_{size}_login.png")
            p.locator(".st-key-tab_signup button").click(); time.sleep(1.5); p.screenshot(path=f"{out}/{theme}_{size}_signup.png")
            p.locator(".st-key-tab_login button").click(); time.sleep(1.2)
            p.locator(".st-key-lnk_forgot button").click(); time.sleep(1.5); p.screenshot(path=f"{out}/{theme}_{size}_forgot.png")
            em2 = f"shot{random.randint(1,10**9)}@example.com"; auth.register(em2, "Shot", "good-pass-2026", "good-pass-2026"); tk = auth.request_reset(em2)
            q = ctx.new_page(); goto(q, "/", BASE, 2.5); set_theme(q, theme); time.sleep(1)
            # the reset link is a hard load (fresh session): re-apply the theme through the toggle
            goto(q, "/login?reset=" + tk, BASE, 2.5); set_theme(q, theme); time.sleep(1.5)
            q.screenshot(path=f"{out}/{theme}_{size}_reset.png"); b.close()
print("done")
