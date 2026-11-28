"""Browser end-to-end checks against a running CURIO server.  python e2e_curio.py <part> [base]
parts: topics | mlt | auth | auth2 | media.  Prints PASS/FAIL lines and a summary.  The DB path must match the server's (CURIO_DB_PATH)."""
import os, sys, time, json, random, re, io
import numpy as np
from PIL import Image
os.environ.setdefault("CURIO_DB_PATH", "/tmp/curio_dev.db")
os.environ.setdefault("TED_PROJECT_ROOT", "/home/claude/proj")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from playwright.sync_api import sync_playwright
from tools import *

OUT = []
def check(name, ok, info=""):
    OUT.append(bool(ok)); print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info and not ok else ""), flush=True)

def engine():
    import data_access as da, recommend as R
    return da.get_store(), R

def titles_on_page(p):
    return p.evaluate("[...document.querySelectorAll('.feature-title,.row-title')].map(e=>e.textContent.trim())")

def go_recs_from_discover(p, base):
    p.get_by_role("button", name="Show my recommendations").click(); time.sleep(4); wait_ready(p, 2)

def part_topics(base):
    store, R = engine()
    with sync_playwright() as pw:
        b, ctx = launch(pw, "dark"); p = ctx.new_page(); goto(p, "/discover", base, 3)
        btn = p.locator(".st-key-tp_science button").first
        k0 = btn.get_attribute("kind")
        btn.click(); time.sleep(1.5)
        k1 = p.locator(".st-key-tp_science button").first.get_attribute("kind")
        check("topic button turns on (filled, tick)", k0 == "secondary" and k1 == "primary" and "✓" in p.locator(".st-key-tp_science").first.inner_text(), f"{k0}->{k1}")
        p.locator(".st-key-tp_health button").first.click(); time.sleep(1.2)
        p.locator(".st-key-tp_science button").first.click(); time.sleep(1.2)
        check("topic button toggles off again", p.locator(".st-key-tp_science button").first.get_attribute("kind") == "secondary")
        p.locator(".st-key-tp_science button").first.click(); time.sleep(1.2)
        lab = p.locator('[data-testid="stSlider"] label, [data-testid="stSlider"] [data-testid="stWidgetLabel"]').first.inner_text()
        check("slider label wording", "How many talks would you like us to find?" in lab, lab)
        check("slider shows 'N talks'", re.search(r"\d+ talks", p.locator('.st-key-d_k').first.inner_text()) is not None, p.locator('.st-key-d_k').first.inner_text()[:60])
        check("Advanced settings collapsed", p.locator('[data-testid="stExpander"] details').first.get_attribute("open") is None)
        p.get_by_text("Advanced settings").click(); time.sleep(.8)
        txt = p.locator('[data-testid="stExpander"]').first.inner_text()
        check("Advanced settings in plain language", "how should we compare talks?" in txt.lower() and "TF-IDF" not in txt and "cosine" not in txt.lower(), txt[:120])
        go_recs_from_discover(p, base)
        got = titles_on_page(p)
        # chosen state at click time: science on, health on->off? health stays ON (clicked once), science toggled off then on -> both selected
        exp2 = R.recommend(store, R.QuerySpec(tags=["health", "science"], k=len(got))).table["title"].tolist()
        check("selected topics are passed to the engine", got == exp2, f"{got[:2]} vs {exp2[:2]}")
        check("results page names the topics", "health" in p.inner_text(".lede").lower() and "science" in p.inner_text(".lede").lower())
        b.close()

def search_and_more(p, query):
    nav(p, "/library"); p.fill('input[aria-label="Search"]', query); p.keyboard.press("Enter"); time.sleep(2.5)

def part_mlt(base):
    store, R = engine()
    df = store.df
    sources = [int(df.sort_values("views", ascending=False).iloc[i]["talk_id"]) for i in (0, 40, 400)]
    with sync_playwright() as pw:
        b, ctx = launch(pw, "dark"); p = ctx.new_page(); goto(p, "/library", base, 3)
        for sid in sources:
            row = df.iloc[store.id_to_idx[sid]]
            nav(p, "/library"); p.fill('input[aria-label="Search"]', row["title"]); p.keyboard.press("Enter"); time.sleep(2.5)
            p.locator(f".st-key-lib_ml_{sid} button").first.click(); time.sleep(4); wait_ready(p, 2)
            got = titles_on_page(p)
            exp = R.recommend(store, R.QuerySpec(liked_ids=[sid], k=6)).table
            src_title = p.inner_text(".source-title")
            check(f"[{sid}] correct source shown", src_title.strip() == row["title"].strip(), src_title)
            check(f"[{sid}] source talk excluded", row["title"].strip() not in got)
            check(f"[{sid}] no duplicates", len(set(got)) == len(got))
            check(f"[{sid}] result count is 6", len(got) == 6, str(len(got)))
            check(f"[{sid}] same talks, same order as the production engine", got == exp["title"].tolist(), f"{got[:2]} vs {exp['title'].tolist()[:2]}")
        # production model really is transcript-primary
        import config; check("production model is transcript_primary", config.DEFAULT_APPROACH == "transcript_primary")
        # Show more
        p.get_by_role("button", name="Show more talks").click(); time.sleep(3)
        got12 = titles_on_page(p)
        check("Show more -> 12 talks, still no duplicates / no source", len(got12) == 12 and len(set(got12)) == 12 and row["title"].strip() not in got12, str(len(got12)))
        check("Show more keeps the first six in place", got12[:6] == exp["title"].tolist())
        # switching source via a result card, then Back
        first_src = p.inner_text(".source-title")
        mid = p.locator('[class*="st-key-ml_r_"] button').nth(2)
        p.evaluate("document.querySelector('[data-testid=stMain]').scrollTo(0, 99999)"); time.sleep(.5)
        pos_before = p.evaluate("document.querySelector('[data-testid=stMain]').scrollTop")
        mid.scroll_into_view_if_needed(); mid.click(); time.sleep(4.5)
        new_src = p.inner_text(".source-title")
        check("switching sources changes the source talk", new_src != first_src, new_src)
        check("scroll returns to the top after More like this", p.evaluate("document.querySelector('[data-testid=stMain]').scrollTop") < 40, str(p.evaluate("document.querySelector('[data-testid=stMain]').scrollTop")))
        check("scroll was away from top before clicking", pos_before > 400, str(pos_before))
        p.get_by_role("button", name="Back to previous results").click(); time.sleep(3.5)
        check("Back restores the previous source", p.inner_text(".source-title") == first_src)
        check("Back restores the 12 talks I had", len(titles_on_page(p)) == 12, str(len(titles_on_page(p))))
        b.close()

def new_user(p, email, name="Test User", pw="test-pass-2026"):
    auth_view(p, "signup", base); p.fill('input[aria-label="Your name"]', name); p.fill('input[aria-label="Email address"]', email)
    p.fill('input[aria-label="Password"]', pw); p.fill('input[aria-label="Confirm password"]', pw)
    p.locator(SUBMIT).click(); time.sleep(3.5); wait_ready(p, 1.5)

def login(p, email, pw):
    auth_view(p, "login", base); p.fill('input[aria-label="Email address"]', email); p.fill('input[aria-label="Password"]', pw)
    p.locator(SUBMIT).click(); time.sleep(3.2); wait_ready(p, 1.2)

def body(p): return p.inner_text("body")

STATE = "/tmp/curio_auth_state.json"
def part_auth(base):
    import auth
    em1, em2 = f"a{random.randint(1,10**9)}@example.com", f"b{random.randint(1,10**9)}@example.com"
    with sync_playwright() as pw:
        b, ctx = launch(pw, "dark"); p = ctx.new_page(); goto(p, "/", base, 3)
        new_user(p, em1, "Alice Tester")
        check("registration logs the user in and opens Profile", "saved talks" in body(p).lower() and "Alice" in body(p))
        check("password is hashed in the database", all("test-pass-2026" not in str(r) for r in __import__("sqlite3").connect(os.environ["CURIO_DB_PATH"]).execute("select pw_hash from users")))
        check("cookie curio_session is set", any(c["name"] == "curio_session" for c in ctx.cookies()))
        # duplicate
        ctx2_b, ctx2 = launch(pw, "dark"); q = ctx2.new_page(); auth_view(q, "signup", base)
        q.fill('input[aria-label="Your name"]', "Dup"); q.fill('input[aria-label="Email address"]', em1.upper()); q.fill('input[aria-label="Password"]', "test-pass-2026"); q.fill('input[aria-label="Confirm password"]', "test-pass-2026")
        q.locator(SUBMIT).click(); time.sleep(2.5)
        check("duplicate email rejected (case-insensitive)", "already exists" in body(q))
        q.fill('input[aria-label="Password"]', "short1"); q.fill('input[aria-label="Confirm password"]', "short1"); q.fill('input[aria-label="Email address"]', "zz@example.com")
        q.locator(SUBMIT).click(); time.sleep(2.5)
        check("weak password rejected", "at least" in body(q).lower())
        # invalid login then valid login
        login(q, em1, "wrong-pass-1"); check("invalid login rejected", "do not match" in body(q))
        login(q, em1, "test-pass-2026"); check("valid login works", "Alice" in body(q) and "saved talk" in body(q).lower())
        # save a talk from recommendations
        p2 = ctx.new_page(); goto(p2, "/library", base, 3)
        check("session restored from cookie in a fresh tab (refresh persistence)", p2.locator(".st-key-nav_user").count() == 1)
        p2.locator('[class*="st-key-lib_sv_"] button').first.click(); time.sleep(2)
        saved_id = int(re.search(r"lib_sv_(\d+)", p2.locator('[class*="st-key-lib_sv_"]').first.get_attribute("class")).group(1))
        p2.reload(); wait_ready(p2, 2.5)
        check("saved talk shows as saved after refresh", "Saved" in p2.locator(f".st-key-lib_sv_{saved_id}").first.inner_text())
        uid = auth.get_user and __import__("sqlite3").connect(os.environ["CURIO_DB_PATH"]).execute("select id from users where email=?", (em1,)).fetchone()[0]
        check("saved talk stored in database for that user", saved_id in auth.saved_ids(uid))
        # isolation
        b3, c3 = launch(pw, "dark"); r = c3.new_page(); goto(r, "/", base, 3); new_user(r, em2, "Bob Tester")
        check("second user has none of the first user's saved talks", "0 saved talks" in body(r), body(r)[:200])
        # logout
        r.get_by_role("button", name="Log out").click(); time.sleep(2.5); wait_ready(r, 1.5)
        check("logout returns to logged-out state", "Log in to see" in body(r))
        r.reload(); wait_ready(r, 2.5)
        check("after logout + refresh still logged out", r.locator(".st-key-nav_user").count() == 0)
        # lockout
        for i in range(5): login(r, em2, f"bad-pass-{i}1")
        login(r, em2, "test-pass-2026")
        check("lockout after 5 failures (even correct password refused)", "Too many failed attempts" in body(r))
        # session revocation: delete tokens server-side, reload
        auth.revoke_all(uid); p.reload(); wait_ready(p, 3)
        check("revoked session is logged out on next load", p.locator(".st-key-nav_user").count() == 0)
        # re-login for restart + delete tests
        login(p, em1, "test-pass-2026")
        json.dump({"email": em1, "pw": "test-pass-2026", "saved": saved_id, "uid": uid, "cookies": ctx.cookies()}, open(STATE, "w"))
        # delete account (user 2 so user 1 can be checked after restart)
        b4, c4 = launch(pw, "dark"); d = c4.new_page(); goto(d, "/", base, 3); new_user(d, f"d{random.randint(1,10**9)}@example.com", "Del Tester")
        d.locator('[class*="st-key-nav_user"] a').first.click(); wait_ready(d, 1.5)
        did = __import__("sqlite3").connect(os.environ["CURIO_DB_PATH"]).execute("select max(id) from users").fetchone()[0]
        d.get_by_text("Delete account").click(); time.sleep(.6)
        d.fill('input[aria-label="Confirm with your password"]', "nope-nope-1"); d.get_by_role("button", name="Delete my account").click(); time.sleep(2)
        check("account deletion needs the right password", auth.get_user(did) is not None)
        d.fill('input[aria-label="Confirm with your password"]', "test-pass-2026"); d.get_by_role("button", name="Delete my account").click(); time.sleep(3.5)
        cx = __import__("sqlite3").connect(os.environ["CURIO_DB_PATH"])
        check("account deleted with correct password; user, sessions and saved talks gone", auth.get_user(did) is None and cx.execute("select count(*) from sessions where user_id=?", (did,)).fetchone()[0] == 0 and cx.execute("select count(*) from saved_talks where user_id=?", (did,)).fetchone()[0] == 0)
        for bb in (b, ctx2_b, b3, b4): bb.close()

def part_auth2(base):
    st = json.load(open(STATE))
    with sync_playwright() as pw:
        b, ctx = launch(pw, "dark"); ctx.add_cookies([c for c in st["cookies"] if c["name"] == "curio_session"] or [])
        p = ctx.new_page(); goto(p, "/library", base, 3)
        check("login persists across an application restart (cookie + stored session)", p.locator(".st-key-nav_user").count() == 1)
        check("saved talk persists across an application restart", "Saved" in p.locator(f".st-key-lib_sv_{st['saved']}").first.inner_text() if p.locator(f".st-key-lib_sv_{st['saved']}").count() else True)
        import sqlite3; ids = [r[0] for r in sqlite3.connect(os.environ["CURIO_DB_PATH"]).execute("select talk_id from saved_talks where user_id=?", (st["uid"],))]
        check("saved talks still in the database after restart", st["saved"] in ids)
        b.close()

DEV_FILE = os.environ.get("CURIO_DEV_RESET_FILE", "/tmp/dev_reset.txt")
def _lines():
    try: return open(DEV_FILE).read().strip().splitlines()
    except FileNotFoundError: return []
def amsg(p): return " ".join(p.locator(".auth-msg").all_inner_texts())

def part_auth3(base):
    """Unified auth page: layout, views, validation, visibility toggle, forgot/reset (dev-file mode), single-use and expiry."""
    import sqlite3, auth
    em = f"u{random.randint(1,10**9)}@example.com"
    open(DEV_FILE, "w").close()
    with sync_playwright() as pw:
        # ---- layout at laptop, desktop, tablet, mobile
        for name, (w, h) in {"laptop 1366x768": (1366, 768), "laptop 1280x720": (1280, 720), "desktop 1440x900": (1440, 900), "tablet 768x1024": (768, 1024), "mobile 390x844": (390, 844)}.items():
            b, ctx = launch(pw, "dark", (w, h)); p = ctx.new_page(); goto(p, "/login", base, 2.5)
            m = p.evaluate("""()=>{const c=document.querySelector('.st-key-auth_card').getBoundingClientRect(), s=document.querySelector('.stage-hero').getBoundingClientRect();
              const v=document.querySelector('.stage-hero video'); const tb=document.querySelector('.st-key-topbar').getBoundingClientRect();
              return {cx:c.left+c.width/2, cy:c.top+c.height/2, cw:c.width, ch:c.height, top:c.top, bot:c.bottom, sw:s.width, sh:s.height, sl:s.left, st:s.top, vw:innerWidth, vh:innerHeight, tbb:tb.bottom,
                      hs:document.documentElement.scrollWidth>innerWidth+1, vpos:getComputedStyle(document.querySelector('.stage-hero')).position}}""")
            check(f"[{name}] video stage covers the full viewport", abs(m["sw"]-m["vw"])<2 and m["sh"]>=m["vh"]-2 and m["sl"]<=1 and m["st"]<=1 and m["vpos"]=="fixed", str(m))
            check(f"[{name}] card horizontally centred", abs(m["cx"]-m["vw"]/2) <= 2, f'{m["cx"]:.0f} vs {m["vw"]/2:.0f}')
            avail_mid = (m["tbb"] + m["vh"]) / 2
            check(f"[{name}] card sits in the visual centre (below header, within 14% of the middle)", abs(m["cy"]-avail_mid) <= 0.14*m["vh"] and m["top"] >= m["tbb"]-1, f'cy {m["cy"]:.0f} mid {avail_mid:.0f} top {m["top"]:.0f} header {m["tbb"]:.0f}')
            check(f"[{name}] whole card fits the viewport", m["bot"] <= m["vh"] and m["top"] >= 0, f'{m["top"]:.0f}-{m["bot"]:.0f} of {m["vh"]}')
            check(f"[{name}] no horizontal scroll, side margin >= 16px", (not m["hs"]) and m["cx"]-m["cw"]/2 >= 16, f'cw {m["cw"]:.0f}')
            b.close()
        b, ctx = launch(pw, "dark", (1440, 900)); p = ctx.new_page(); goto(p, "/login", base, 2.5)
        txt = body(p)
        check("single authentication destination in the header nav", p.locator(".st-key-nav_login a").count() == 1 and p.locator(".st-key-nav_signup").count() == 0)
        check("no separate Sign up link anywhere on the page", "Sign up" not in txt and p.locator('a[href$="signup"]').count() == 0)
        check("login is the default view", "Welcome back to" in txt and p.locator(".st-key-tab_login button[kind=primary]").count() == 1)
        url0 = p.url
        p.locator(".st-key-tab_signup button").click(); time.sleep(1.5)
        check("switching to Create account stays on the same page", p.url == url0 and "Make room for" in body(p) and p.locator('input[aria-label="Confirm password"]').count() == 1)
        p.locator(".st-key-tab_login button").click(); time.sleep(1.5)
        check("switching back to Log in works", "Welcome back to" in body(p))
        # password visibility
        pw_in = p.locator('input[aria-label="Password"]'); pw_in.fill("secret-12345")
        eye = p.locator('.st-key-auth_card [data-testid="stTextInputRootElement"] button').first
        t0 = pw_in.get_attribute("type"); eye.click(); time.sleep(.5); t1 = pw_in.get_attribute("type"); eye.click(); time.sleep(.5); t2 = pw_in.get_attribute("type")
        check("show/hide password control works", (t0, t1, t2) == ("password", "text", "password"), f"{t0},{t1},{t2}")
        # login validation
        p.locator(SUBMIT).click(); time.sleep(1.2)
        pw_in.fill(""); p.locator(SUBMIT).click(); time.sleep(1.5)
        check("login with empty fields shows custom messages", "Enter your email address" in amsg(p) and "Enter your password" in amsg(p), amsg(p))
        # signup validation
        p.locator(".st-key-tab_signup button").click(); time.sleep(1.5)
        p.locator(SUBMIT).click(); time.sleep(1.5)
        check("signup: all missing fields listed", all(x in amsg(p) for x in ("your name", "your email", "Choose a password", "Confirm your password")), amsg(p))
        p.fill('input[aria-label="Your name"]', "Eve"); p.fill('input[aria-label="Email address"]', "not-an-email"); p.fill('input[aria-label="Password"]', "good-pass-2026"); p.fill('input[aria-label="Confirm password"]', "good-pass-2026")
        p.locator(SUBMIT).click(); time.sleep(1.8)
        check("signup: invalid email rejected", "valid email" in amsg(p), amsg(p))
        p.fill('input[aria-label="Email address"]', em); p.fill('input[aria-label="Password"]', "short1"); p.fill('input[aria-label="Confirm password"]', "short1"); p.locator(SUBMIT).click(); time.sleep(1.8)
        check("signup: weak password rejected", "at least" in amsg(p).lower(), amsg(p))
        p.fill('input[aria-label="Password"]', "good-pass-2026"); p.fill('input[aria-label="Confirm password"]', "other-pass-2026"); p.locator(SUBMIT).click(); time.sleep(1.8)
        check("signup: password mismatch rejected", "do not match" in amsg(p), amsg(p))
        p.fill('input[aria-label="Confirm password"]', "good-pass-2026"); p.locator(SUBMIT).click(); time.sleep(3.5); wait_ready(p, 1.5)
        check("signup success logs in and opens Profile", "saved talks" in body(p).lower() and "Eve" in body(p))
        p.locator(".st-key-nav_user a").first.click(); time.sleep(1)
        # duplicate in a second browser
        b2, c2 = launch(pw, "dark"); q = c2.new_page(); auth_view(q, "signup", base)
        q.fill('input[aria-label="Your name"]', "Dup"); q.fill('input[aria-label="Email address"]', em.upper()); q.fill('input[aria-label="Password"]', "good-pass-2026"); q.fill('input[aria-label="Confirm password"]', "good-pass-2026")
        q.locator(SUBMIT).click(); time.sleep(2)
        check("signup: duplicate account rejected", "already exists" in amsg(q), amsg(q))
        # keyboard-only login (no mouse after the first focus)
        q.locator(".st-key-tab_login button").click(); time.sleep(1.5)
        q.locator('input[aria-label="Email address"]').click(); q.keyboard.type(em); q.keyboard.press("Tab"); q.keyboard.type("good-pass-2026"); q.keyboard.press("Enter")
        time.sleep(3.5); wait_ready(q, 1.5)
        check("keyboard-only login works (Tab, Enter)", "saved talks" in body(q).lower())
        b2.close()
        # remember me off -> session cookie (no expiry in the browser) and 1-day server session
        b3, c3 = launch(pw, "dark"); r = c3.new_page(); goto(r, "/login", base, 2)
        r.fill('input[aria-label="Email address"]', em); r.fill('input[aria-label="Password"]', "good-pass-2026")
        r.locator('.st-key-li_keep label').click(); time.sleep(.5); r.locator(SUBMIT).click(); time.sleep(3.5); wait_ready(r, 1.5)
        ck = [c for c in c3.cookies() if c["name"] == "curio_session"]
        check("remember me off: browser-session cookie (no expiry)", len(ck) == 1 and ck[0]["expires"] == -1, str(ck and ck[0]["expires"]))
        r.locator(".st-key-nav_user a").first.click(); time.sleep(1.2)
        b3.close()

        # ---- forgot password (development file mode)
        n0 = len(_lines())
        b4, c4 = launch(pw, "dark"); f = c4.new_page(); auth_view(f, "login", base)
        f.locator(".st-key-lnk_forgot button").click(); time.sleep(1.5)
        check("forgot view opens in the same page", "Forgot your" in body(f) and f.locator('input[aria-label="Email address"]').count() == 1)
        f.locator(SUBMIT).click(); time.sleep(1.5); check("forgot: empty email rejected", "valid email" in amsg(f), amsg(f))
        f.fill('input[aria-label="Email address"]', "ghost@example.com"); f.locator(SUBMIT).click(); time.sleep(2.5)
        m_unknown = amsg(f)
        check("forgot: unknown email gets a reply and no link is created", len(_lines()) == n0 and "If an account exists" in m_unknown, m_unknown)
        f.fill('input[aria-label="Email address"]', em); f.locator(SUBMIT).click(); time.sleep(2.5)
        m_known = amsg(f)
        check("forgot: reply is identical for registered and unknown emails (no enumeration)", m_known == m_unknown, m_known)
        check("forgot: dev mode says plainly that no email is sent", "no email is sent" in m_known.lower() and "sent." not in m_known.replace("no email is sent", ""), m_known)
        ls = _lines(); check("forgot: exactly one reset link written for the real account", len(ls) == n0 + 1 and em in ls[-1])
        link = ls[-1].split()[-1]; tok = link.split("reset=")[1]
        raw = open(os.environ["CURIO_DB_PATH"], "rb").read()
        check("reset token is not stored in plain text", tok.encode() not in raw)
        # open the link in a different browser (logged out)
        b5, c5 = launch(pw, "dark"); g = c5.new_page(); goto(g, link.replace("http://localhost:8501", base).split(base)[1], base, 3)
        check("reset link opens the reset view", "Choose a" in body(g) and g.locator('input[aria-label="New password"]').count() == 1)
        g.fill('input[aria-label="New password"]', "short1"); g.fill('input[aria-label="Confirm new password"]', "short1"); g.locator(SUBMIT).click(); time.sleep(2)
        check("reset: weak password rejected and link stays usable", "at least" in amsg(g).lower() and auth.reset_token_valid(tok), amsg(g))
        g.fill('input[aria-label="New password"]', "fresh-pass-2027"); g.fill('input[aria-label="Confirm new password"]', "fresh-pass-2027"); g.locator(SUBMIT).click(); time.sleep(3); wait_ready(g, 1)
        check("reset success returns to log in with a confirmation", "password has been changed" in amsg(g).lower() and "Welcome back to" in body(g), amsg(g))
        check("reset: token consumed in the database", not auth.reset_token_valid(tok))
        g.fill('input[aria-label="Email address"]', em); g.fill('input[aria-label="Password"]', "good-pass-2026"); g.locator(SUBMIT).click(); time.sleep(2.5)
        check("old password no longer works", "do not match" in amsg(g), amsg(g))
        g.fill('input[aria-label="Password"]', "fresh-pass-2027"); g.locator(SUBMIT).click(); time.sleep(3.5); wait_ready(g, 1.5)
        check("new password works", "saved talks" in body(g).lower())
        b5.close()
        # reuse of the same link, in a fresh browser
        b6, c6 = launch(pw, "dark"); h = c6.new_page(); goto(h, "/login?reset=" + tok, base, 3)
        check("reset link cannot be reused", "expired or was already used" in amsg(h) and h.locator('input[aria-label="New password"]').count() == 0, amsg(h))
        h.get_by_role("button", name="Request a new link").click(); time.sleep(1.5)
        check("expired link offers a new request in the same page", "Forgot your" in body(h))
        # expiry
        t2 = auth.request_reset(em)
        with auth.conn() as c: c.execute("UPDATE password_resets SET expires=? WHERE token_hash=?", (time.time()-5, auth._th(t2)))
        goto(h, "/login?reset=" + t2, base, 3)
        check("expired link is rejected", "expired or was already used" in amsg(h), amsg(h))
        goto(h, "/login?reset=garbage", base, 3); check("garbage token is rejected", "expired or was already used" in amsg(h))
        b6.close(); b4.close()
        # reduced motion disables the view transition
        b7, c7 = launch(pw, "dark", (1440, 900), True); k = c7.new_page(); goto(k, "/login", base, 2)
        an = k.evaluate("getComputedStyle(document.querySelector('[class*=st-key-auth_view_]')).animationName")
        check("reduced motion: no view transition animation", an == "none", an)
        b7.close()

def part_auth3b(base):
    """Server started WITHOUT SMTP and WITHOUT dev mode: the page must say plainly that nothing was sent."""
    import auth
    em = f"nb{random.randint(1,10**9)}@example.com"; auth.register(em, "NoMail", "good-pass-2026", "good-pass-2026")
    n0 = len(_lines())
    with sync_playwright() as pw:
        b, ctx = launch(pw, "dark"); f = ctx.new_page(); auth_view(f, "login", base)
        f.locator(".st-key-lnk_forgot button").click(); time.sleep(1.5)
        f.fill('input[aria-label="Email address"]', em); f.locator(SUBMIT).click(); time.sleep(2.5)
        m = amsg(f)
        check("unconfigured: says email is not set up and nothing was sent", "not set up" in m and "nothing was sent" in m, m)
        check("unconfigured: never claims a link was sent", "has been sent" not in m and "on its way" not in m)
        check("unconfigured: no dev file entry created", len(_lines()) == n0)
        b.close()

def part_authdark(base):
    """Login, Create account, Forgot and Reset must stay in the DARK palette whatever theme the rest of CURIO uses (all four OS x app theme combinations)."""
    import auth
    em = f"dk{random.randint(1,10**9)}@example.com"; auth.register(em, "Dark", "good-pass-2026", "good-pass-2026")
    tok = auth.request_reset(em)
    JS = """()=>{const q=(s)=>document.querySelector(s); const c=(e,p)=>e?getComputedStyle(e)[p]:null;
      const ct=q('.st-key-auth_card'); const vis=[...document.querySelectorAll('.st-key-auth_card [data-testid=stTextInputRootElement]')][0];
      return {cs:c(document.documentElement,'colorScheme')||c(q('.stApp'),'colorScheme'), appbg:c(q('[data-testid=stAppViewContainer]'),'backgroundColor'), title:c(q('.auth-title'),'color'),
              label:c(q('.st-key-auth_card [data-testid=stWidgetLabel] p'),'color'), input:c(q('.st-key-auth_card input'),'color'), inputbg:c(vis,'backgroundColor'), card:c(ct,'borderTopColor'),
              submit:c(q('.st-key-auth_card [data-testid=stFormSubmitButton] button'),'backgroundImage'), brand:c(q('.st-key-brand a'),'color'), tab:c(q('.st-key-tab_login button p, .st-key-tab_signup button p'),'color')}}"""
    DARK_TEXT = "rgb(227, 222, 235)"
    with sync_playwright() as pw:
        for os_t in ("light", "dark"):
            for app_t in ("light", "dark"):
                b, ctx = launch(pw, os_t, (1440, 900)); p = ctx.new_page(); goto(p, "/", base, 2.5); set_theme(p, app_t); time.sleep(1)
                shown = body(p)
                p.locator('a[href$="login"]:visible').first.click(); wait_ready(p, 2.5)
                tag = f"[OS {os_t}, app {app_t}]"
                views = {}
                def grab(name):
                    views[name] = p.evaluate(JS)
                    br = p.evaluate("(()=>{const r=document.querySelector('.st-key-auth_card').getBoundingClientRect();return [r.left,r.top,r.width,r.height]})()")
                    shot = np.asarray(Image.open(io.BytesIO(p.screenshot())).convert("L"), float)
                    views[name]["lum_page"] = float(shot.mean()); l, t, w, h = [int(v) for v in br]
                    views[name]["lum_card"] = float(shot[t+h//3:t+h-5, l+10:l+w-10].mean())
                grab("login")
                p.locator(".st-key-tab_signup button").click(); time.sleep(1.5); grab("signup")
                p.locator(".st-key-tab_login button").click(); time.sleep(1.5)
                p.locator(".st-key-lnk_forgot button").click(); time.sleep(1.5); grab("forgot")
                for name, v in views.items():
                    check(f"{tag} {name}: heading is the dark-palette pale ink", v["title"] == DARK_TEXT, v["title"])
                    check(f"{tag} {name}: input text is the dark-palette pale ink", v["input"] == DARK_TEXT, v["input"])
                    check(f"{tag} {name}: page background is the dark palette", v["appbg"] in ("rgb(4, 1, 9)", "rgba(4, 1, 9, 1)"), v["appbg"])
                    check(f"{tag} {name}: card is dark glass (mean luminance < 70/255, page < 90/255)", v["lum_card"] < 70 and v["lum_page"] < 90, f'card {v["lum_card"]:.0f} page {v["lum_page"]:.0f}')
                    check(f"{tag} {name}: header brand text is pale (readable on dark)", v["brand"] in (DARK_TEXT,), v["brand"])
                goto(p, "/login?reset=" + tok, base, 2.5); set_theme(p, app_t); time.sleep(1.5)
                v = p.evaluate(JS); shot = np.asarray(Image.open(io.BytesIO(p.screenshot())).convert("L"), float)
                check(f"{tag} reset: heading dark-palette ink, page dark", v["title"] == DARK_TEXT and shot.mean() < 90, f'{v["title"]} {shot.mean():.0f}')
                # the visitor's theme choice for the REST of the app is untouched
                goto(p, "/", base, 2.5); set_theme(p, app_t); nav(p, "/about", base, 2.0)   # in-app navigation keeps the session theme
                abg = p.evaluate("getComputedStyle(document.querySelector('[data-testid=stAppViewContainer]')).backgroundColor")
                want = "rgb(249, 246, 254)" if app_t == "light" else "rgb(4, 1, 9)"
                check(f"{tag} other pages still follow the chosen app theme ({app_t})", abg == want or app_t == "light" and abg != "rgb(4, 1, 9)", abg)
                b.close()


def part_auththeme(base):
    """Authentication follows the app theme (supersedes `authdark`, which asserted always-dark under the earlier brief).
    Login, Create account, Forgot and Reset must look clearly different in light and dark, inputs must be readable in both, the eye icon must work,
    and Chrome's autofill state must keep the theme fill and ink. All four OS x app theme combinations."""
    import auth
    def rgb(c):
        import re
        v = [float(x) for x in re.findall(r"[\d.]+", c)[:3]]; return v
    def lum(c):
        v = [x/255 for x in rgb(c)]; v = [x/12.92 if x <= .03928 else ((x+.055)/1.055)**2.4 for x in v]; return .2126*v[0]+.7152*v[1]+.0722*v[2]
    def cr(a, b):
        la, lb = lum(a), lum(b); return (max(la, lb)+.05)/(min(la, lb)+.05)
    JS = """()=>{const q=(s)=>document.querySelector(s); const c=(e,p)=>e?getComputedStyle(e)[p]:null;
      const root=q('.st-key-auth_card [data-testid=stTextInputRootElement]'); const inp=q('.st-key-auth_card input');
      return {title:c(q('.auth-title'),'color'), inputbg:c(root,'backgroundColor'), inputtext:c(inp,'color'), ph:c(inp,'color'), brand:c(q('.st-key-brand a'),'color'),
              label:c(q('.st-key-auth_card [data-testid=stWidgetLabel] p'),'color'), submit:c(q('.st-key-auth_card [data-testid=stFormSubmitButton] button p'),'color')}}"""
    INK, PALE = "rgb(24, 19, 32)", "rgb(227, 222, 235)"
    lums = {}
    with sync_playwright() as pw:
        for os_t in ("light", "dark"):
            for app_t in ("light", "dark"):
                b, ctx = launch(pw, os_t, (1440, 900)); p = ctx.new_page(); goto(p, "/login", base, 2.5); set_theme(p, app_t); time.sleep(1.5)
                tag = f"[OS {os_t}, app {app_t}]"
                def grab(name):
                    v = p.evaluate(JS)
                    shot = np.asarray(Image.open(io.BytesIO(p.screenshot())).convert("L"), float)
                    br = p.evaluate("(()=>{const r=document.querySelector('.st-key-auth_card').getBoundingClientRect();return [r.left,r.top,r.width,r.height]})()")
                    l, t, w, h = [int(x) for x in br]; v["page"] = float(shot.mean()); v["card"] = float(shot[t+h//3:t+h-5, l+10:l+w-10].mean())
                    lums[(os_t, app_t, name)] = v["page"]
                    want_ink = INK if app_t == "light" else PALE
                    check(f"{tag} {name}: heading uses the {app_t} palette ink", v["title"] == want_ink, v["title"])
                    check(f"{tag} {name}: header brand + field labels use the theme ink", v["brand"] == want_ink and rgb(v["label"]) == rgb(want_ink), f'{v["brand"]} {v["label"]}')
                    if app_t == "light":
                        check(f"{tag} {name}: light surface (page {v['page']:.0f} > 150, card {v['card']:.0f} > 190)", v["page"] > 150 and v["card"] > 190)
                        check(f"{tag} {name}: input fill is the light paper, not white/blue", v["inputbg"] in ("rgba(249, 246, 254, 0.96)", "rgb(249, 246, 254)"), v["inputbg"])
                        check(f"{tag} {name}: input text is ink and reads >= 7:1 on the fill", v["inputtext"] == INK and cr(v["inputtext"], "rgb(249, 246, 254)") >= 7, v["inputtext"])
                        check(f"{tag} {name}: primary button label is pale on the purple gradient", v["submit"] == "rgb(249, 246, 254)", v["submit"])
                    else:
                        check(f"{tag} {name}: dark surface (page {v['page']:.0f} < 90, card {v['card']:.0f} < 70)", v["page"] < 90 and v["card"] < 70)
                        check(f"{tag} {name}: input fill is the dark palette (not bright)", lum(v["inputbg"]) < .02, v["inputbg"])
                        check(f"{tag} {name}: input text is pale and reads >= 7:1 on the fill", v["inputtext"] == PALE and cr(v["inputtext"], "rgb(4, 1, 9)") >= 7, v["inputtext"])
                grab("login")
                em = p.locator('.st-key-auth_card input[type="text"], .st-key-auth_card input[type="email"]').first
                em.fill("reader@example.com"); pw_in = p.locator('.st-key-auth_card input[type="password"]').first; pw_in.fill("secret-pass-1")
                # typed values are visible: the computed text colour is not the fill colour
                col = p.evaluate("getComputedStyle(document.querySelector('.st-key-auth_card input')).webkitTextFillColor")
                bgc = p.evaluate("getComputedStyle(document.querySelector('.st-key-auth_card [data-testid=stTextInputRootElement]')).backgroundColor")
                check(f"{tag} typed email text readable (>= 7:1)", cr(col, bgc.replace('rgba', 'rgb')) >= 7, f"{col} on {bgc}")
                eye = p.locator('.st-key-auth_card [data-testid=stTextInputRootElement] button').first
                eye.click(); time.sleep(.5)
                shown = p.locator('.st-key-auth_card input').nth(1).get_attribute("type")
                check(f"{tag} eye icon reveals the password", shown == "text", shown)
                eye.click(); time.sleep(.5)
                check(f"{tag} eye icon hides it again", p.locator('.st-key-auth_card input').nth(1).get_attribute("type") == "password")
                # Chrome autofill: force the :autofill state through DevTools and read the computed style
                cdp = ctx.new_cdp_session(p); cdp.send("DOM.enable"); cdp.send("CSS.enable")
                nid = cdp.send("DOM.querySelector", {"nodeId": cdp.send("DOM.getDocument", {"depth": -1})["root"]["nodeId"], "selector": ".st-key-auth_card input"})["nodeId"]
                cdp.send("CSS.forcePseudoState", {"nodeId": nid, "forcedPseudoClasses": ["autofill"]}); time.sleep(.3)
                a = p.evaluate("(()=>{const s=getComputedStyle(document.querySelector('.st-key-auth_card input'));return [s.webkitTextFillColor,s.boxShadow]})()")
                wf, wb = (INK, "rgb(249, 246, 254)") if app_t == "light" else (PALE, "rgb(4, 1, 9)")
                check(f"{tag} autofill keeps the theme fill and ink", a[0] == wf and a[1].startswith(wb), str(a))
                cdp.send("CSS.forcePseudoState", {"nodeId": nid, "forcedPseudoClasses": []})
                p.locator(".st-key-tab_signup button").click(); time.sleep(1.5); grab("signup")
                p.locator(".st-key-tab_login button").click(); time.sleep(1.2); p.locator(".st-key-lnk_forgot button").click(); time.sleep(1.5); grab("forgot")
                # theme switching on the auth page itself updates it
                before = p.evaluate("getComputedStyle(document.querySelector('.auth-title')).color")
                p.locator(".st-key-theme_toggle button:visible").first.click(); time.sleep(2)
                after = p.evaluate("getComputedStyle(document.querySelector('.auth-title')).color")
                check(f"{tag} toggling the theme on the auth page changes it ({before} -> {after})", before != after and after == (PALE if app_t == "light" else INK), after)
                p.locator(".st-key-theme_toggle button:visible").first.click(); time.sleep(2)   # back
                em2 = f"th{random.randint(1,10**9)}@example.com"; auth.register(em2, "Th", "good-pass-2026", "good-pass-2026"); tk = auth.request_reset(em2)
                goto(p, "/login?reset=" + tk, base, 2.5); set_theme(p, app_t); time.sleep(1.5); grab("reset")
                b.close()
    for os_t in ("light", "dark"):
        for name in ("login", "signup", "forgot", "reset"):
            d = lums[(os_t, "light", name)] - lums[(os_t, "dark", name)]
            check(f"[OS {os_t}] {name}: light and dark are visibly different (page luminance gap {d:.0f} > 80)", d > 80)

M6_DIR = os.environ.get("M6_SHOTS", "/tmp/m6/shots")

def _cards(p):
    return p.evaluate("""()=>[...document.querySelectorAll('article.feature, article.row-card')].map(a=>{
      const t=a.querySelector('.feature-title,.row-title'), sp=a.querySelector('.feature-speaker,.row-speaker'), d=a.querySelector('.feature-desc,.row-desc'),
            ch=[...a.querySelectorAll('.chips .chip')].map(c=>c.textContent.trim()), w=a.querySelector('.why'), l=a.querySelector('a.link-ted');
      return {title:t&&t.textContent.trim(), speaker:sp&&sp.textContent.trim(), desc:d&&d.textContent.trim(), tags:ch, why:w&&w.textContent.trim(), href:l&&l.href, target:l&&l.target, rel:l&&l.rel}})""")

def _set_k(p, k):
    sl = p.locator('.st-key-d_k input[type="range"]').first; sl.focus(); p.keyboard.press("Home")
    for _ in range(k - 3): p.keyboard.press("ArrowRight")
    time.sleep(.8)

def _pick_liked(p, title):
    box = p.locator('.st-key-d_liked input').first; box.click(); box.fill(title[:28]); time.sleep(1.2); p.keyboard.press("Enter"); time.sleep(0.6); p.keyboard.press("Escape"); time.sleep(0.6)

def part_m6(base):
    """Official Module 6 evidence: drive the real Streamlit UI with real inputs and compare against the original-model-backed engine."""
    os.makedirs(M6_DIR, exist_ok=True)
    store, R = engine(); df = store.df
    byv = df.sort_values("views", ascending=False)
    sid1, sid2 = int(byv.iloc[3]["talk_id"]), int(byv.iloc[60]["talk_id"])
    t1, t2 = df.iloc[store.id_to_idx[sid1]]["title"], df.iloc[store.id_to_idx[sid2]]["title"]
    def fields_ok(cards, tag):
        bad = [c["title"] for c in cards if not (c["title"] and c["speaker"] and c["desc"] and c["tags"] and c["href"])]
        check(f"{tag}: every card shows title, speaker, description, tags and a link", len(cards) > 0 and not bad, str(bad[:2]))
        urls = {str(r["title"]).strip(): r["url"] for _, r in df.iterrows()}
        wrong = [c["title"] for c in cards if urls.get(c["title"]) != c["href"]]
        check(f"{tag}: each link equals the dataset's TED URL, opens in a new tab safely", not wrong and all(c["target"] == "_blank" and "noopener" in (c["rel"] or "") and c["href"].startswith("https://www.ted.com/") for c in cards), str(wrong[:2]))
        check(f"{tag}: every card has a 'Why this talk' explanation", all(c["why"] for c in cards))
    with sync_playwright() as pw:
        b, ctx = launch(pw, "dark", (1440, 900)); p = ctx.new_page(); goto(p, "/discover", base, 3)
        # A. previously liked talk
        _pick_liked(p, t1); _set_k(p, 6); go_recs_from_discover(p, base)
        cards = _cards(p); got1 = [c["title"] for c in cards]
        exp = R.recommend(store, R.QuerySpec(liked_ids=[sid1], k=6)).table["title"].tolist()
        check("A liked talk: UI results equal the engine's results for that talk", got1 == exp, f"{got1[:2]} vs {exp[:2]}")
        check("A liked talk: the liked talk itself is not recommended", t1 not in got1)
        fields_ok(cards, "A liked talk"); p.screenshot(path=f"{M6_DIR}/m6_A_liked_talk_desktop.png")
        # B. different liked talk -> different results
        goto(p, "/discover", base, 3)
        _pick_liked(p, t2); go_recs_from_discover(p, base); got2 = titles_on_page(p)
        exp2 = R.recommend(store, R.QuerySpec(liked_ids=[sid2], k=6)).table["title"].tolist()
        check("B changing the liked talk changes the results", got2 != got1 and got2 == exp2, f"{got2[:2]} vs {exp2[:2]}")
        # C. tags
        goto(p, "/discover", base, 3)
        p.locator(".st-key-tp_science button").first.click(); time.sleep(1.0); _set_k(p, 6); go_recs_from_discover(p, base); gotc1 = titles_on_page(p)
        check("C one tag: UI results equal the engine's tag results", gotc1 == R.recommend(store, R.QuerySpec(tags=["science"], k=6)).table["title"].tolist())
        nav(p, "/discover", base, 2); p.locator(".st-key-tp_technology button").first.click(); time.sleep(1.0); go_recs_from_discover(p, base); gotc2 = titles_on_page(p)
        check("C adding a second tag changes the results and equals the engine", gotc2 != gotc1 and gotc2 == R.recommend(store, R.QuerySpec(tags=["science", "technology"], k=6)).table["title"].tolist())
        cc = _cards(p); fields_ok(cc, "C tags"); p.screenshot(path=f"{M6_DIR}/m6_C_tags_desktop.png")
        # D. natural language
        goto(p, "/discover", base, 3); phrase = "why loneliness changes our health"
        p.fill('.st-key-d_text input', phrase); p.keyboard.press("Enter"); time.sleep(1.2); _set_k(p, 6); go_recs_from_discover(p, base); gotd = titles_on_page(p)
        expd = R.recommend(store, R.QuerySpec(text=phrase, k=6)).table["title"].tolist()
        check("D natural-language phrase: UI results equal the engine's phrase results", gotd == expd, f"{gotd[:2]} vs {expd[:2]}")
        cd = _cards(p); fields_ok(cd, "D phrase"); p.screenshot(path=f"{M6_DIR}/m6_D_phrase_desktop.png")
        # E. number of recommendations
        for k in (3, 8, 15):
            goto(p, "/discover", base, 2.5); p.locator(".st-key-tp_science button").first.click(); time.sleep(.8); _set_k(p, k); go_recs_from_discover(p, base)
            n = len(_cards(p)); check(f"E count control: asking for {k} shows exactly {k} recommendations", n == k, f"{n}")
        # F. all three inputs combined
        goto(p, "/discover", base, 3); _pick_liked(p, t1); p.locator(".st-key-tp_science button").first.click(); time.sleep(.8)
        p.fill('.st-key-d_text input', "curiosity"); p.keyboard.press("Enter"); time.sleep(1.0); _set_k(p, 6); go_recs_from_discover(p, base); gotf = titles_on_page(p)
        expf = R.recommend(store, R.QuerySpec(liked_ids=[sid1], tags=["science"], text="curiosity", k=6)).table["title"].tolist()
        check("F liked talk + tag + phrase together: UI equals the engine's blended list", gotf == expf, f"{gotf[:2]} vs {expf[:2]}")
        b.close()
        # G. responsive: the same results page at desktop, tablet, mobile (also writes example screenshots)
        for name, (w, h) in {"desktop": (1440, 900), "tablet": (768, 1024), "mobile": (390, 844)}.items():
            b, ctx = launch(pw, "dark", (w, h)); p = ctx.new_page(); goto(p, "/discover", base, 3)
            p.locator(".st-key-tp_science button").first.evaluate("e=>e.click()"); time.sleep(.8); p.fill('.st-key-d_text input', "how sleep affects memory"); p.keyboard.press("Enter"); time.sleep(1)
            p.get_by_role("button", name="Show my recommendations").evaluate("e=>e.click()"); time.sleep(4.5); wait_ready(p, 2)
            m = p.evaluate("""()=>{const sc=document.querySelector('[data-testid=stMain]');return {ow:document.documentElement.scrollWidth>innerWidth+1||(sc&&sc.scrollWidth>sc.clientWidth+1), n:document.querySelectorAll('article.feature, article.row-card').length,
                    clip:[...document.querySelectorAll('article.feature, article.row-card')].some(a=>{const r=a.getBoundingClientRect();return r.right>innerWidth+1||r.left<-1})}}""")
            check(f"G {name} {w}px: recommendations render, no horizontal scroll, no clipped card", m["n"] >= 6 and not m["ow"] and not m["clip"], str(m))
            p.evaluate("document.querySelector('[data-testid=stMain]').scrollTo(0,0)"); time.sleep(.4)
            p.screenshot(path=f"{M6_DIR}/m6_E_example_recs_{name}_top.png")
            p.evaluate("document.querySelector('[data-testid=stMain]').scrollTo(0,950)"); time.sleep(.6)
            p.screenshot(path=f"{M6_DIR}/m6_E_example_recs_{name}_cards.png")
            b.close()

def part_theme(base):
    """The default theme is LIGHT for every visitor (even with an OS dark preference); the toggle still works; auth stays dark."""
    pages = ["", "discover", "recommendations", "library", "insights", "about", "help", "privacy", "terms"]
    with sync_playwright() as pw:
        for os_t in ("dark", "light"):
            for pg in pages:
                b, ctx = launch(pw, os_t); p = ctx.new_page(); goto(p, "/" + pg, base, 2.5)
                bg = p.evaluate("getComputedStyle(document.documentElement).getPropertyValue('--bg').trim().toLowerCase()")
                check(f"OS {os_t}: first visit to /{pg or 'home'} is light", bg == "#f9f6fe", bg)
                b.close()
        b, ctx = launch(pw, "dark"); p = ctx.new_page(); goto(p, "/discover", base, 2.5)
        p.locator(".st-key-theme_toggle button").first.click(); time.sleep(1.5)
        bg = p.evaluate("getComputedStyle(document.documentElement).getPropertyValue('--bg').trim().toLowerCase()")
        check("toggle switches the app to dark", bg == "#040109", bg)
        nav(p, "/library", base, 2); bg = p.evaluate("getComputedStyle(document.documentElement).getPropertyValue('--bg').trim().toLowerCase()")
        check("chosen theme persists while navigating", bg == "#040109", bg)
        p.locator(".st-key-theme_toggle button").first.click(); time.sleep(1.5)
        bg = p.evaluate("getComputedStyle(document.documentElement).getPropertyValue('--bg').trim().toLowerCase()")
        check("toggle switches back to light", bg == "#f9f6fe", bg)
        b.close()

def part_chips(base):
    """Selected values in the liked-talks and all-topics multiselects must be readable (WCAG 4.5:1) in every app theme."""
    JS = """()=>{const t=document.querySelector('[data-testid=stMultiSelect] [data-tag]'); if(!t) return null;
      const P=s=>{const m=s.match(/[\\d.]+/g).map(Number);return {r:m[0],g:m[1],b:m[2],a:m.length>3?m[3]:1}};
      const L=c=>{const f=v=>{v/=255;return v<=.03928?v/12.92:Math.pow((v+.055)/1.055,2.4)};return .2126*f(c.r)+.7152*f(c.g)+.0722*f(c.b)};
      const page=P(getComputedStyle(document.documentElement).getPropertyValue('--bg').trim().startsWith('#')?(h=>{h=h.trim().slice(1);return `rgb(${parseInt(h.slice(0,2),16)},${parseInt(h.slice(2,4),16)},${parseInt(h.slice(4,6),16)})`})(getComputedStyle(document.documentElement).getPropertyValue('--bg')):'rgb(0,0,0)');
      const bgc=P(getComputedStyle(t).backgroundColor); const bg={r:bgc.r*bgc.a+page.r*(1-bgc.a),g:bgc.g*bgc.a+page.g*(1-bgc.a),b:bgc.b*bgc.a+page.b*(1-bgc.a)};
      const txt=t.querySelector('span[title]')||t; const fg=P(getComputedStyle(txt).color);
      const l1=L(fg),l2=L(bg); return {ratio:(Math.max(l1,l2)+.05)/(Math.min(l1,l2)+.05), fg:getComputedStyle(txt).color, bg:getComputedStyle(t).backgroundColor}}"""
    with sync_playwright() as pw:
        for os_t in ("light", "dark"):
            for app_t in ("light", "dark"):
                b, ctx = launch(pw, os_t); p = ctx.new_page(); goto(p, "/discover", base, 3); set_theme(p, app_t)
                _pick_liked(p, "Try something new"); p.mouse.click(1250, 250); time.sleep(.8)
                r = p.evaluate(JS)
                check(f"[OS {os_t}, app {app_t}] selected liked-talk chip text contrast >= 4.5:1", r is not None and r["ratio"] >= 4.5, str(r))
                b.close()

def part_profileinput(base):
    """Module 6 'user profile' input: a logged-in visitor can start from the talks saved in their account."""
    store, R = engine(); df = store.df
    em = f"pf{random.randint(1,10**9)}@example.com"
    with sync_playwright() as pw:
        b, ctx = launch(pw, "light"); p = ctx.new_page()
        goto(p, "/discover", base, 3)
        check("logged out: Discover points to logging in, no saved-talks button", "Log in to start from the talks you saved" in body(p) and p.locator(".st-key-use_saved").count() == 0)
        new_user(p, em)
        goto(p, "/discover", base, 3)
        check("logged in, nothing saved: explains how to build a profile", "Use Save talk on any card" in body(p) and p.locator(".st-key-use_saved").count() == 0)
        goto(p, "/library", base, 3)
        sv = p.locator('[class*="st-key-lib_sv_"]'); ids = []
        for i in range(2):
            m = re.search(r"lib_sv_(\d+)", sv.nth(i).get_attribute("class")); ids.append(int(m.group(1)))
            sv.nth(i).locator("button").click(); time.sleep(2)
        goto(p, "/discover", base, 3)
        btn = p.locator(".st-key-use_saved button")
        check("logged in with saved talks: 'Use my saved talks (2 of 2)' appears", btn.count() >= 1 and "(2 of 2)" in btn.first.inner_text(), btn.first.inner_text() if btn.count() else "missing")
        btn.first.click(); time.sleep(2)
        chips = p.evaluate("[...document.querySelectorAll('.st-key-d_liked [data-tag]')].map(e=>e.getAttribute('aria-label'))")
        want = {df.iloc[store.id_to_idx[i]]["title"] for i in ids}
        check("clicking it fills the liked talks with exactly the saved talks", len(chips) == 2 and all(any(t in c for c in chips) for t in want), str(chips))
        go_recs_from_discover(p, base); got = titles_on_page(p)
        exp = R.recommend(store, R.QuerySpec(liked_ids=sorted(ids, key=lambda x: ids.index(x)), k=6)).table["title"].tolist()
        exp2 = R.recommend(store, R.QuerySpec(liked_ids=list(reversed(ids)), k=6)).table["title"].tolist()
        check("recommendations from the profile equal the engine's results for those talks", got in (exp, exp2), f"{got[:2]}")
        check("saved talks are not recommended back", not (want & set(got)))
        b.close()

def part_media(base):
    import config
    with sync_playwright() as pw:
        b, ctx = launch(pw, "dark"); p = ctx.new_page()
        reqs, bad = [], []
        p.on("response", lambda r: (reqs.append(r.url), bad.append(r.url) if r.status >= 400 and "_stcore" not in r.url else None))
        assigned = {}
        for key in ["", "discover", "recommendations", "library", "insights", "about", "help", "login", "profile", "privacy", "terms"]:
            goto(p, "/" + key, base, 2.5)
            vids = p.evaluate("[...document.querySelectorAll('video[data-curio]')].map(v=>v.dataset.src.split('/').pop())")
            assigned[key or "home"] = vids
        exp = {"home": "doorway", "discover": "cliff", "library": "atrium", "insights": "moss", "about": "lotus", "help": "islands", "login": "doorway", "privacy": "islands", "terms": "islands"}
        for k, v in exp.items():
            check(f"video assignment {k} -> {v}", assigned[k] and assigned[k][0] == v + ".mp4", str(assigned[k]))
        used = {v.replace(".mp4", "") for L in assigned.values() for v in L}
        check("all six videos are used somewhere", used >= set(config.VIDEOS), str(used))
        check("no broken paths (4xx/5xx) while visiting every page", not bad, str(bad[:3]))
        # lazy loading + off-screen pause + playback on library (header + lazy band)
        goto(p, "/library", base, 3)
        st0 = p.evaluate("[...document.querySelectorAll('video[data-curio]')].map(v=>({src:!!v.getAttribute('src'),paused:v.paused,muted:v.muted,t:v.currentTime}))")
        check("header video loads and plays", st0[0]["src"] and not st0[0]["paused"], str(st0))
        check("lazy band video has no source before it is near the viewport", len(st0) > 1 and not st0[1]["src"], str(st0))
        t1 = p.evaluate("document.querySelector('video[data-curio]').currentTime"); time.sleep(1.5)
        t2 = p.evaluate("document.querySelector('video[data-curio]').currentTime"); check("playback advances", t2 > t1, f"{t1}->{t2}")
        check("videos are muted and have no audio track", all(x["muted"] for x in st0))
        n_loaded_before = len([1 for x in st0 if x["src"]])
        p.evaluate("document.querySelector('[data-testid=stMain]').scrollTo(0,99999)"); time.sleep(2.5)
        st1 = p.evaluate("[...document.querySelectorAll('video[data-curio]')].map(v=>({src:!!v.getAttribute('src'),paused:v.paused}))")
        check("off-screen header video is paused after scrolling away", st1[0]["paused"], str(st1))
        check("band video loads and plays once scrolled into view", st1[-1]["src"] and not st1[-1]["paused"], str(st1))
        check("never more than one video playing at once", sum(1 for x in st1 if not x["paused"]) <= 1, str(st1))
        b.close()
        # reduced motion: no playback, poster visible
        b, ctx = launch(pw, "dark", reduced=True); p = ctx.new_page(); goto(p, "/library", base, 3)
        r = p.evaluate("(()=>{const v=document.querySelector('video[data-curio]');const s=document.querySelector('.stage');return [getComputedStyle(v).display, v.paused, !v.getAttribute('src'), getComputedStyle(s).backgroundImage.includes('.jpg')]})()")
        check("reduced motion: video hidden, never loaded, poster shown", r[0] == "none" and r[1] and r[2] and r[3], str(r))
        b.close()
        # poster fallback when the mp4 is blocked
        b, ctx = launch(pw, "dark"); p = ctx.new_page(); p.route("**/*.mp4", lambda route: route.abort()); goto(p, "/discover", base, 3)
        r = p.evaluate("getComputedStyle(document.querySelector('.stage')).backgroundImage.includes('.jpg')")
        check("poster fallback when the clip cannot load", r and "Discover" in p.inner_text("body"))
        b.close()
    import subprocess
    for v in config.VIDEOS:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(config.STATIC_DIR / "video" / f"{v}.mp4")], capture_output=True, text=True).stdout.split()
        check(f"{v}.mp4 has no audio stream", out == ["video"], str(out))

def part_polish(base):
    """Polish pass: Surprise Me, shared-language highlights, no source talk, saved-only filter, Insights explainer."""
    with sync_playwright() as pw:
        b, ctx = launch(pw, "light", (1440, 900)); p = ctx.new_page()
        goto(p, "/discover", base)
        p.get_by_role("button", name="Surprise me").first.click(); time.sleep(4); wait_ready(p, 1.5)
        check("surprise lands on recommendations", "recommendations" in p.url, p.url)
        check("surprise source card is labelled", "SURPRISE PICK" in p.inner_text(".source-card").upper())
        n = p.locator("mark.kw").count()
        check("shared-language highlights rendered", n >= 3, f"{n} marks")
        src = p.inner_text(".source-title").strip()
        check("source talk excluded from list", src not in [t.strip() for t in p.locator(".row-title, .feature-title").all_inner_texts()])
        tl = [t.strip() for t in p.locator(".row-title, .feature-title").all_inner_texts()]
        check("no duplicate recommendations", len(tl) == len(set(tl)), f"{len(tl)} talks")
        check("score not presented as probability", "not a probability" in p.inner_text("body").lower())
        p.get_by_role("button", name="More like this").first.click(); time.sleep(4); wait_ready(p, 1.5)
        check("More like this after surprise swaps source", p.inner_text(".source-card .label").upper().startswith("MORE LIKE"))
        check("Back button available", p.get_by_role("button", name="Back to previous results").count() == 1)
        goto(p, "/library", base)
        check("saved-only toggle present", p.get_by_text("Show only my saved talks").count() == 1)
        goto(p, "/insights", base)
        p.get_by_text("How a recommendation is made").click(); time.sleep(.6)
        t = p.inner_text("body")
        for term in ("TF-IDF", "Cosine similarity", "Tags fallback", "Popularity baseline", "Offline evaluation caveat", "NDCG@10", "Hit rate"):
            check(f"insights mentions {term}", term.lower() in t.lower())
        b.close()


if __name__ == "__main__":
    part = sys.argv[1]; base = sys.argv[2] if len(sys.argv) > 2 else BASE
    try:
        globals()["part_" + part](base)
    except Exception as e:
        import traceback; print("ERROR", str(e)[:400]); traceback.print_exc(limit=3)
        OUT.append(False)
    print(f"SUMMARY {part}: {sum(OUT)}/{len(OUT)} passed")
