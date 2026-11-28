"""Screenshot every page in light and dark at desktop (1440), tablet (768) and mobile (390).  python shoot_all.py <outdir>"""
import sys, os, random, time
from playwright.sync_api import sync_playwright
from tools import *
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
PAGES = ["home", "discover", "recommendations", "library", "insights", "about", "help", "profile", "privacy", "terms"]
AUTH = ["login", "signup", "forgot", "reset"]
if len(sys.argv) > 2:   # optional: only these pages (comma list), e.g. privacy,terms
    PAGES = ["home"] + [k for k in sys.argv[2].split(",") if k not in AUTH]
    AUTH = [k for k in sys.argv[2].split(",") if k in AUTH]
with sync_playwright() as pw:
    for theme in ("light", "dark"):
        for vp, size in VIEWPORTS.items():
            b, ctx = launch(pw, theme, size); p = ctx.new_page()
            goto(p, "/", BASE, 3); set_theme(p, theme)
            def snap(name, p=p):
                time.sleep(1.2); p.evaluate("document.querySelectorAll('video').forEach(v=>{try{v.pause()}catch(e){}})")
                # the real scroller is stMain: capture its full height by enlarging the viewport for the shot only
                h = p.evaluate("document.querySelector('[data-testid=stMain]').scrollHeight")
                p.set_viewport_size({"width": size[0], "height": min(max(h, size[1]), 6000)}); time.sleep(1.5)
                p.screenshot(path=f"{out}/{theme}_{vp}_{name}.png"); p.set_viewport_size({"width": size[0], "height": size[1]}); time.sleep(.6)
            def open_page(key):
                p.keyboard.press("Escape"); time.sleep(.3)
                if p.locator(f'a[href="{key}"], a[href$="/{key}"]').count() and p.locator(f'a[href="{key}"], a[href$="/{key}"]').first.is_visible():
                    nav(p, "/" + key)
                else:
                    p.locator(".st-key-nav_menu button").first.click(); time.sleep(.6)
                    p.locator(f'.st-key-nav_menu_body a[href="{key}"], .st-key-nav_menu_body a[href$="/{key}"]').first.click(); wait_ready(p, 1.5)
            snap("home")
            for key in PAGES[1:]:
                if key == "recommendations":
                    open_page("discover")
                    for i in (0, 2):
                        t = p.locator(".st-key-topic_grid button").nth(i); t.evaluate("e=>e.click()"); time.sleep(1.2)
                    g = p.get_by_role("button", name="Show my recommendations"); g.evaluate("e=>e.click()"); time.sleep(4); wait_ready(p, 2.5)
                elif key == "profile":
                    open_page("login"); p.locator(".st-key-tab_signup button").evaluate("e=>e.click()"); time.sleep(1.4)
                    p.fill('input[aria-label="Your name"]', "Shot User"); p.fill('input[aria-label="Email address"]', f"s{random.randint(1,10**9)}@example.com")
                    p.fill('input[aria-label="Password"]', "shot-pass-2026"); p.fill('input[aria-label="Confirm password"]', "shot-pass-2026")
                    p.locator(SUBMIT).evaluate("e=>e.click()"); time.sleep(4); wait_ready(p, 2)
                    open_page("library"); time.sleep(1.5)
                    for i in range(2):
                        p.locator('[class*="st-key-lib_sv_"] button').nth(i).click(); time.sleep(1.5)
                    open_page("profile"); time.sleep(1.5)
                else:
                    open_page(key)
                snap(key)
            for key in AUTH:   # fresh, logged-out page per auth view
                if key == AUTH[0]: ctx.clear_cookies()   # the profile step above signed up, which would redirect /login to the profile
                q = ctx.new_page(); goto(q, "/login", BASE, 2)   ; set_theme(q, theme)   # auth follows the app theme; scripts/auth_shots.py is the dedicated auth screenshot script
                if key == "signup":
                    q.locator(".st-key-tab_signup button").evaluate("e=>e.click()"); time.sleep(1.6)
                elif key == "forgot":
                    q.locator(".st-key-lnk_forgot button").evaluate("e=>e.click()"); time.sleep(1.6)
                    q.fill('input[aria-label="Email address"]', "someone@example.com"); q.locator(SUBMIT).evaluate("e=>e.click()"); time.sleep(2.5)
                elif key == "reset":
                    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
                    import auth as _a, sqlite3
                    em = f"reset{random.randint(1,10**9)}@example.com"
                    _a.register(em, "Reset User", "shot-pass-2026", "shot-pass-2026")
                    tk = _a.request_reset(em)
                    goto(q, f"/login?reset={tk}", BASE, 2.2); time.sleep(1.5)
                snap(key, q); q.close()
            b.close()
print("done")
